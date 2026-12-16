#! /usr/bin/env python
"""Script to generate plots and statistics comparing K38A Drp1 positive,
K38A negative, Drp1+MFF, Drp1+Mitotracker, and Noncorrelated (5-way comparison),
following the quantification approaches from mitochondria_statistics.py
and stats_constrictions.py."""

import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

from morphometrics_stats import (Experiment, Tomogram, weighted_median,
    weighted_histogram_peak, statistics, histogram, twod_histogram,
    barchart, double_barchart, ks_statistics, bootstrap,
    scatter_regression)

# Custom colors for 5-way comparison (Okabe-Ito colorblind-safe palette)
# Order: Noncor, Mito, MFF, K38A-, K38A+
vermillion = [0.835, 0.369, 0.0, 0.9]            # #D55E00
vermillion_light = [0.835, 0.369, 0.0, 0.3]
reddish_purple = [0.8, 0.475, 0.655, 0.9]        # #CC79A7
reddish_purple_light = [0.8, 0.475, 0.655, 0.3]
bluish_green = [0.0, 0.62, 0.451, 0.9]           # #009E73
bluish_green_light = [0.0, 0.62, 0.451, 0.3]
blue = [0.0, 0.447, 0.698, 0.9]                  # #0072B2
blue_light = [0.0, 0.447, 0.698, 0.3]
orange = [0.902, 0.624, 0.0, 0.9]                # #E69F00
orange_light = [0.902, 0.624, 0.0, 0.3]

colors = [vermillion, reddish_purple, bluish_green, orange, blue]
colors_light = [vermillion_light, reddish_purple_light, bluish_green_light, orange_light, blue_light]

# Constants
junction_minimum = 19  # nm
junction_maximum = 40  # nm
CONSTRICTION_THRESHOLDS = [50, 100, 150, 200]  # nm - multiple thresholds for analysis
OMM_DISTANCE_THRESHOLD = 150  # nm - default for section 12b
ER_CONTACT_THRESHOLD = 35  # nm (consistent with mitochondria_statistics.py)
VESICLE_CONTACT_THRESHOLD = 50  # nm

# Constriction category boundaries for binned analyses
CLOSE_CONSTRICTION_MAX = 75     # nm - close constriction upper bound
MEDIUM_CONSTRICTION_MAX = 150   # nm - medium constriction upper bound (also non-constriction lower bound)

# K38A positive tomograms (Drp1-associated constrictions observed)
POSITIVE_TOMOS = {
    "BAB043_5_L14_ts_002_10A_labels",
    "BAB043_5_L14_ts_006_10A_labels",
    "BAB043_5_L18_ts_003_10A_labels",
    "BAB043_5_L22_ts_005_10A_labels",
    "BAB043_5_L27_ts_008_10A_labels",
    "BAB043_5_L5_ts_003_10A_labels",
    "BAB043_5_L27_ts_005_10A_labels",
    "BAB043_5_L31_ts_003_10A_labels",
}

# Load data
# K38A_PKL overrides the K38A pickle path (e.g. a pre-L22-reseg backup) without
# touching the other datasets; defaults to the working-directory pickle.
K38A_PKL = os.environ.get("K38A_PKL", "drp1_k38a.pkl")
print(f"Unpickling K38A Drp1 data from {K38A_PKL}")
with open(K38A_PKL, 'rb') as f:
    k38a = pickle.load(f)

print("Unpickling MFF data")
with open('mff.pkl', 'rb') as f:
    mff = pickle.load(f)

print("Unpickling Mitotracker data")
with open('mitotracker.pkl', 'rb') as f:
    mitotracker = pickle.load(f)

print("Unpickling Noncorrelated data")
with open('noncorrelated.pkl', 'rb') as f:
    noncorrelated = pickle.load(f)

# Define the 5 groups: (experiment, group_index, filter_function)
groups = [
    (noncorrelated, 0, lambda name: True),               # all Noncorrelated tomos
    (mitotracker, 1, lambda name: True),                 # all Mitotracker tomos
    (mff, 2, lambda name: True),                          # all MFF tomos
    (k38a, 3, lambda name: name not in POSITIVE_TOMOS),  # K38A negatives
    (k38a, 4, lambda name: name in POSITIVE_TOMOS),      # K38A positives
]

# Diagnostic: print all tomogram names per group
group_names = ["Noncorrelated", "Drp1+Mitotracker", "Drp1+MFF", "K38A Negative", "K38A Positive"]
for (experiment, idx, filter_fn), gname in zip(groups, group_names):
    tomo_names = [n for n in sorted(experiment.tomograms.keys()) if filter_fn(n)]
    print(f"\n{gname} ({len(tomo_names)} tomograms):")
    for name in tomo_names:
        surfaces = list(experiment.tomograms[name].dataframe_names)
        print(f"  {name}: surfaces={surfaces}")

# Print available columns for first tomogram with OMM/IMM in each dataset
for experiment, idx, filter_fn in groups:
    for name, tomogram in experiment.tomograms.items():
        if filter_fn(name) and tomogram.has_key("OMM"):
            print(f"\nOMM columns ({group_names[idx]}, {name}): {list(tomogram['OMM'].columns)}")
            break
    for name, tomogram in experiment.tomograms.items():
        if filter_fn(name) and tomogram.has_key("IMM"):
            print(f"IMM columns ({group_names[idx]}, {name}): {list(tomogram['IMM'].columns)}")
            break

# Outlier removal toggle. Default on -> outputs to output_5way. Set
# REMOVE_OUTLIERS=0 to disable Tukey IQR dropout; outputs then go to a separate
# output_5way_nodropout directory so the two can be compared side by side.
REMOVE_OUTLIERS = os.environ.get("REMOVE_OUTLIERS", "1") not in ("0", "false", "False", "")

# OUTPUT_ROOT relocates the figure output directory (default: cwd), so a source-
# data pass can render into a throwaway location instead of clobbering outputs.
# SOURCE_DIR, if set (absolute path), makes histogram() also emit <plot>_source.csv
# plot-source files there.
OUTPUT_ROOT = os.environ.get("OUTPUT_ROOT", os.getcwd())
SOURCE_DIR = os.environ.get("SOURCE_DIR") or None

# Set up output directory
startdir = os.getcwd()
output_dir = os.path.join(OUTPUT_ROOT,
                          "output_5way" if REMOVE_OUTLIERS else "output_5way_nodropout")
os.makedirs(output_dir, exist_ok=True)
os.makedirs(os.path.join(output_dir, "permito"), exist_ok=True)
os.chdir(output_dir)

# Safe wrappers to guard against empty datasets and filter NaN values
def safe_statistics(datasets, *args, **kwargs):
    """Call statistics() only if all datasets are non-empty, after filtering NaN values."""
    # Filter out NaN values from each dataset
    filtered_datasets = []
    for d in datasets:
        if isinstance(d, list):
            filtered = [x for x in d if not (isinstance(x, float) and np.isnan(x))]
            filtered_datasets.append(filtered)
        else:
            filtered_datasets.append(d)

    kwargs.setdefault('custom_colors', colors)
    kwargs.setdefault('separator_after', 3)
    kwargs.setdefault('remove_outliers', REMOVE_OUTLIERS)
    if all(len(d) > 0 for d in filtered_datasets):
        statistics(filtered_datasets, *args, **kwargs)
    else:
        print(f"  Skipping statistics for {args[0] if args else kwargs.get('basename', '?')} - empty dataset(s) after NaN filtering")

def safe_ks_statistics(datasets, *args, **kwargs):
    """Call ks_statistics() only if all datasets are non-empty, after filtering NaN values."""
    # Filter out NaN values from each dataset
    filtered_datasets = []
    for d in datasets:
        if isinstance(d, list):
            filtered = [x for x in d if not (isinstance(x, float) and np.isnan(x))]
            filtered_datasets.append(filtered)
        else:
            filtered_datasets.append(d)

    if all(len(d) > 0 for d in filtered_datasets):
        ks_statistics(filtered_datasets, *args, **kwargs)
    else:
        print(f"  Skipping KS statistics - empty dataset(s) after NaN filtering")

def safe_histogram(data, areas, *args, **kwargs):
    """Call histogram() only if all data lists are non-empty, after filtering NaN values.
    Also generates a companion area-weighted KDE plot saved alongside the histogram."""
    # Filter out NaN values from data and corresponding areas
    filtered_data = []
    filtered_areas = []
    for d, a in zip(data, areas):
        if isinstance(d, list) and isinstance(a, list):
            # Filter out entries where either data or area is NaN
            valid_indices = [i for i, (x, y) in enumerate(zip(d, a))
                           if not ((isinstance(x, float) and np.isnan(x)) or
                                  (isinstance(y, float) and np.isnan(y)))]
            filtered_d = [d[i] for i in valid_indices]
            filtered_a = [a[i] for i in valid_indices]
            filtered_data.append(filtered_d)
            filtered_areas.append(filtered_a)
        else:
            filtered_data.append(d)
            filtered_areas.append(a)

    kwargs.setdefault('custom_colors', colors)
    kwargs.setdefault('custom_colors_light', colors_light)
    if SOURCE_DIR:
        kwargs.setdefault('source_dir', SOURCE_DIR)
    if not all(len(d) > 0 for d in filtered_data):
        print(f"  Skipping histogram - empty dataset(s) after NaN filtering")
        return

    histogram(filtered_data, filtered_areas, *args, **kwargs)

    # --- companion KDE ---
    xrange  = kwargs.get('range', None)
    xlabel  = kwargs.get('xlabel', args[2] if len(args) > 2 else '')
    figsize = kwargs.get('figsize', (6, 4))
    logx    = kwargs.get('logx', False)
    hist_filename = kwargs.get('filename', 'hist.svg')
    kde_filename  = hist_filename.replace('.svg', '_kde.svg')
    # labels is args[0], title is args[1] (or passed as a keyword)
    hist_labels = args[0] if args else []
    title       = kwargs.get('title', args[1] if len(args) > 1 else '')

    if xrange is None:
        return  # can't draw a meaningful KDE without an explicit range

    from scipy.stats import gaussian_kde as _gaussian_kde
    # For a log-x histogram, fit and evaluate the KDE in log10 space and plot it
    # against the original x on a log axis (mirrors histogram()'s logx handling);
    # otherwise work in linear space.
    if logx:
        grid = np.linspace(np.log10(xrange[0]), np.log10(xrange[1]), 500)
        x_plot = 10 ** grid
    else:
        grid = np.linspace(xrange[0], xrange[1], 500)
        x_plot = grid
    fig, ax = plt.subplots(figsize=figsize)
    for idx, (d, w, label) in enumerate(zip(filtered_data, filtered_areas, hist_labels)):
        if len(d) < 2:
            continue
        d_arr = np.array(d, dtype=float)
        w_arr = np.array(w, dtype=float)
        if logx:
            keep = d_arr > 0                      # log needs strictly positive values
            d_arr, w_arr = d_arr[keep], w_arr[keep]
            if len(d_arr) < 2:
                continue
            fit_vals = np.log10(d_arr)
            lo, hi = np.log10(xrange[0]), np.log10(xrange[1])
        else:
            fit_vals = d_arr
            lo, hi = xrange[0], xrange[1]
        pad = (hi - lo) * 0.05
        mask = (fit_vals >= lo - pad) & (fit_vals <= hi + pad)
        fit_fit, w_fit = fit_vals[mask], w_arr[mask]
        if len(fit_fit) < 2:
            continue
        kde     = _gaussian_kde(fit_fit, weights=w_fit, bw_method='scott')
        density = kde(grid)
        ax.plot(x_plot, density, color=colors[idx], linewidth=2, label=label)
        ax.fill_between(x_plot, density, color=colors_light[idx])
        ax.axvline(x_plot[np.argmax(density)], linestyle="--",
                   color=colors[idx], linewidth=1)
    if logx:
        ax.set_xscale('log')
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Area-Weighted Density")
    ax.set_title(title)
    ax.set_xlim(xrange)
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    plt.tight_layout()
    fig.savefig(kde_filename, bbox_inches='tight')
    fig.savefig(kde_filename[:-3] + "png", bbox_inches='tight', dpi=300)
    plt.close(fig)

def multi_barchart(bars_list, errors_list, xlabels, title, ylabel,
                   legends, filename="multi_barchart.svg", figsize=(6, 3)):
    """Side-by-side grouped bar chart for N groups."""
    n_groups = len(bars_list)
    x = np.arange(len(bars_list[0]))
    barwidth = 0.8 / n_groups
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_title(title)
    for i, (bars, errors) in enumerate(zip(bars_list, errors_list)):
        ax.bar(x + i * barwidth, bars, yerr=errors, width=barwidth,
               color=colors_light[i], edgecolor=colors[i], label=legends[i])
    ax.set_ylabel(ylabel)
    ax.set_xticks(x + barwidth)
    ax.set_xticklabels(xlabels)
    ax.legend()
    plt.tight_layout()
    fig.savefig(filename, bbox_inches='tight')
    fig.savefig(filename[:-3] + "png", bbox_inches='tight')
    plt.close(fig)

# Common labels
labels = ["Noncor", "Mito", "MFF", "K38A-", "K38A+"]
conditions = ["Noncorrelated", "Drp1+Mitotracker", "Drp1+MFF", "K38A Negative", "K38A Positive"]
morphologies = ["Noncorrelated", "Drp1+Mitotracker", "Drp1+MFF", "K38A Negative", "K38A Positive"]

##############################################################################
# 1. OMM-IMM Distance
##############################################################################
print("OMM-IMM Distance")
distances = [[], [], [], [], []]
areas = [[], [], [], [], []]
ns = [0, 0, 0, 0, 0]
distance_peak_sets = [[], [], [], [], []]

for experiment, idx, filter_fn in groups:
    for name, tomogram in experiment.tomograms.items():
        if not filter_fn(name):
            continue
        if not tomogram.has_key("OMM"):
            continue
        if not tomogram.has_key("IMM"):
            continue
        if "IMM_dist" not in tomogram["OMM"].columns:
            continue
        omm = tomogram["OMM"]
        ns[idx] += 1
        distance_peak_sets[idx].append(
            weighted_histogram_peak(omm["IMM_dist"], omm["area"], 100, [5, 25]))
        distances[idx].extend(omm["IMM_dist"])
        areas[idx].extend(omm["area"])
        histogram([omm["IMM_dist"]], [omm["area"]], [name],
                  f"IMM-OMM Dist ({name})", "Distance (nm)",
                  filename=f"permito/IMM-OMM_dist_{name}.svg",
                  bins=100, range=[5, 25], legend=False)

norm_areas = [list(np.array(a) / sum(a)) if sum(a) > 0 else a for a in areas]
all_areas = [sum(a) for a in areas]
safe_histogram(distances, norm_areas, labels, "OMM-IMM distance",
          xlabel="OMM-IMM Distance (nm)",
          filename="immdist_comparison.svg", bins=100, range=[5, 25])
safe_statistics(distance_peak_sets, "OMM-IMM Distance", conditions, morphologies,
           test_type="Peaks", filename="imm_omm_distance_violin.csv",
           ylabel="Distance (nm)")
safe_ks_statistics(distances, all_areas, ns, conditions, morphologies,
              "IMM-OMM Distance", filename="imm_omm_distance_ks.csv")

##############################################################################
# 2. OMM-ER Distance
##############################################################################
print("OMM-ER Distance")
distances = [[], [], [], [], []]
areas = [[], [], [], [], []]
ns = [0, 0, 0, 0, 0]
distance_peak_sets = [[], [], [], [], []]

for experiment, idx, filter_fn in groups:
    for name, tomogram in experiment.tomograms.items():
        if not filter_fn(name):
            continue
        if not tomogram.has_key("OMM"):
            continue
        omm = tomogram["OMM"]
        if "ER_dist" not in omm.columns:
            continue
        ns[idx] += 1
        distance_peak_sets[idx].append(
            weighted_histogram_peak(omm["ER_dist"], omm["area"], 100, [5, 40]))
        distances[idx].extend(omm["ER_dist"])
        areas[idx].extend(omm["area"])
        histogram([omm["ER_dist"]], [omm["area"]], [name],
                  f"OMM-ER Dist ({name})", "Distance (nm)",
                  filename=f"permito/OMM-ER_dist_{name}.svg",
                  bins=100, range=[5, 40], legend=False)

norm_areas = [list(np.array(a) / sum(a)) if sum(a) > 0 else a for a in areas]
all_areas = [sum(a) for a in areas]
safe_histogram(distances, norm_areas, labels, "OMM-ER distance",
          xlabel="OMM-ER Distance (nm)",
          filename="omm_er_comparison.svg", bins=100, range=[5, 40])
safe_statistics(distance_peak_sets, "OMM-ER Distance", conditions, morphologies,
           test_type="Peaks", filename="omm_er_distance_violin.csv",
           ylabel="Distance (nm)")
safe_ks_statistics(distances, all_areas, ns, conditions, morphologies,
              "OMM-ER Distance", filename="omm_er_distance_ks.csv")

##############################################################################
# 3. 2D Distance Correlation (ER dist vs IMM dist)
##############################################################################
print("2D Distance Correlation")
for (experiment, idx, filter_fn), group_label in zip(groups, conditions):
    imm_distances = []
    er_distances = []
    areas_2d = []
    for name, tomogram in experiment.tomograms.items():
        if not filter_fn(name):
            continue
        if not tomogram.has_key("OMM"):
            continue
        omm = tomogram["OMM"]
        if "ER_dist" not in omm.columns:
            continue
        if "IMM_dist" not in omm.columns:
            continue
        er_distances.extend(omm["ER_dist"])
        imm_distances.extend(omm["IMM_dist"])
        areas_2d.extend(omm["area"])
    if len(imm_distances) > 0:
        twod_histogram(imm_distances, er_distances, areas_2d,
                       "OMM-IMM Distance (nm)", "OMM-ER Distance (nm)",
                       f"{group_label}: ER distance vs IMM distance",
                       bins=(30, 30), range=[[5, 30], [5, 50]],
                       filename=f"ER_OMM_IMM_2D_{group_label}.svg",
                       figsize=(4, 4))

##############################################################################
# 4. Absolute Surface Areas
##############################################################################
print("Absolute Surface Areas")
surface_names = ["OMM", "IMM", "ER"]
group_area_dicts = [{s: [] for s in surface_names} for _ in range(5)]

for experiment, idx, filter_fn in groups:
    for name, tomogram in experiment.tomograms.items():
        if not filter_fn(name):
            continue
        for sname in surface_names:
            if tomogram.has_key(sname):
                group_area_dicts[idx][sname].append(sum(tomogram[sname]["area"]))
            else:
                group_area_dicts[idx][sname].append(0)

for i, group_label in enumerate(conditions):
    bars = [np.mean(group_area_dicts[i][s]) / 1000000 for s in surface_names]
    errors = [np.std(group_area_dicts[i][s]) / 1000000 for s in surface_names]
    barchart(bars, errors, surface_names,
             f"Surface area per tomogram - {group_label}",
             ylabel="Area (um^2)",
             filename=f"absolute_areas_{labels[i]}.svg")

bars_list = [[np.mean(group_area_dicts[i][s]) / 1000000 for s in surface_names]
             for i in range(5)]
errors_list = [[np.std(group_area_dicts[i][s]) / 1000000 for s in surface_names]
               for i in range(5)]
multi_barchart(bars_list, errors_list, surface_names,
                "Surface area per tomogram", ylabel="Area (um^2)",
                legends=conditions,
                filename="absolute_areas_comparison.svg")

##############################################################################
# 5. ER Contact Sites
##############################################################################
print("ER Contact Sites")
omm_contact_areas = [[], [], [], [], []]
omm_contact_fractions = [[], [], [], [], []]
er_contact_areas = [[], [], [], [], []]
er_contact_fractions = [[], [], [], [], []]

for experiment, idx, filter_fn in groups:
    for name, tomogram in experiment.tomograms.items():
        if not filter_fn(name):
            continue
        if not tomogram.has_key("OMM"):
            continue
        if not tomogram.has_key("ER"):
            continue
        omm = tomogram["OMM"]
        er = tomogram["ER"]
        if "ER_dist" not in omm.columns:
            continue
        omm_area = sum(omm.area)
        omm_contact_areas[idx].append(omm_area)
        omm_frac = sum(omm[omm["ER_dist"] < ER_CONTACT_THRESHOLD].area) / omm_area
        omm_contact_fractions[idx].append(omm_frac)

        er_area = sum(er.area)
        er_contact_areas[idx].append(er_area)
        if "OMM_dist" in er.columns:
            er_frac = sum(er[er["OMM_dist"] < ER_CONTACT_THRESHOLD].area) / er_area
        else:
            er_frac = float('nan')
        er_contact_fractions[idx].append(er_frac)

# Multi-group barcharts
contact_names = ["OMM", "ER"]
bars_list = []
errors_list = []
for i in range(5):
    bars_list.append([np.mean(omm_contact_areas[i]) / 1000000 if len(omm_contact_areas[i]) > 0 else 0,
                      np.mean(er_contact_areas[i]) / 1000000 if len(er_contact_areas[i]) > 0 else 0])
    errors_list.append([np.std(omm_contact_areas[i]) / 1000000 if len(omm_contact_areas[i]) > 0 else 0,
                        np.std(er_contact_areas[i]) / 1000000 if len(er_contact_areas[i]) > 0 else 0])
multi_barchart(bars_list, errors_list, contact_names,
                "ER contact site area (<30nm)", ylabel="Area (um^2)",
                legends=conditions,
                filename="er_contact_site_areas.svg")

bars_list = []
errors_list = []
for i in range(5):
    bars_list.append([np.mean(omm_contact_fractions[i]) if len(omm_contact_fractions[i]) > 0 else 0,
                      np.mean(er_contact_fractions[i]) if len(er_contact_fractions[i]) > 0 else 0])
    errors_list.append([np.std(omm_contact_fractions[i]) if len(omm_contact_fractions[i]) > 0 else 0,
                        np.std(er_contact_fractions[i]) if len(er_contact_fractions[i]) > 0 else 0])
multi_barchart(bars_list, errors_list, contact_names,
                "Fraction of membrane in ER contact site",
                ylabel="Fraction of total area in contact site",
                legends=conditions,
                filename="er_contact_site_fractions.svg")

# Violin plots
safe_statistics(omm_contact_areas, "OMM-ER Contact Area", conditions, morphologies,
           test_type="Peaks", filename="OMM_ER_Contact_OMM_violin.csv",
           ylabel="OMM Area (nm^2)")
safe_statistics(omm_contact_fractions, "Fraction of OMM contacting ER",
           conditions, morphologies, test_type="Peaks",
           filename="OMM_ER_Fraction_OMM_violin.csv",
           ylabel="Fraction of OMM Area")
safe_statistics(er_contact_areas, "OMM-ER Contact Area", conditions, morphologies,
           test_type="Peaks", filename="OMM_ER_Contact_ER_violin.csv",
           ylabel="ER Area (nm^2)")
safe_statistics(er_contact_fractions, "Fraction of ER contacting OMM",
           conditions, morphologies, test_type="Peaks",
           filename="OMM_ER_Fraction_ER_violin.csv",
           ylabel="Fraction of ER Area")

##############################################################################
# 6. IMM Curvedness (IMM, IBM, cristae, junctions)
##############################################################################
print("IMM Curvedness")
for feature in ['IMM', 'IBM', 'crista', 'junction']:
    basename = f"{feature[0].upper() + feature[1:]} curvedness"
    filename = f"curvedness_{feature}_violin.csv"
    curve_peaks = [[], [], [], [], []]
    ns_curve = [0, 0, 0, 0, 0]
    curvature_lists = [[], [], [], [], []]
    area_lists = [[], [], [], [], []]

    for experiment, idx, filter_fn in groups:
        for name, tomogram in experiment.tomograms.items():
            if not filter_fn(name):
                continue
            if not tomogram.has_key("IMM"):
                continue
            ns_curve[idx] += 1
            imm = tomogram["IMM"]
            if "OMM_dist" not in imm.columns:
                continue
            if feature == 'IBM':
                imm = imm[imm["OMM_dist"] < junction_minimum]
            elif feature == 'crista':
                imm = imm[imm["OMM_dist"] > junction_maximum]
            elif feature == 'junction':
                imm = imm[imm["OMM_dist"] < junction_maximum]
                imm = imm[imm["OMM_dist"] > junction_minimum]
            if len(imm) == 0:
                continue
            curvature_lists[idx].extend(imm["curvedness_VV"])
            curve_peaks[idx].append(
                weighted_histogram_peak(imm["curvedness_VV"], imm["area"], 100, [0, 0.1]))
            area_lists[idx].extend(imm["area"])
            histogram([imm["curvedness_VV"]], [imm["area"]], [name],
                      title=f"{feature} Curvature ({name})",
                      xlabel="Curvature (1/nm)", bins=50,
                      range=[5e-4, 2e-1],
                      filename=f"permito/{feature}_curvature_{name}_xlog.svg",
                      logx=True, legend=False)

    norm_area_lists = [list(np.array(a) / sum(a)) if sum(a) > 0 else a
                       for a in area_lists]
    all_areas_curve = [sum(a) for a in area_lists]
    safe_histogram(curvature_lists, norm_area_lists, labels,
              title=f"{feature[0].upper() + feature[1:]} curvedness",
              xlabel="Curvedness (1/nm)", bins=50, range=[5e-4, 2e-1],
              filename=f"{feature}_curvedness_xlog.svg", logx=True)
    safe_histogram(curvature_lists, norm_area_lists, labels,
              title=f"{feature[0].upper() + feature[1:]} curvedness",
              xlabel="Curvedness (1/nm)", bins=50, range=[0, 0.1],
              filename=f"{feature}_curvedness.svg", logx=False)
    safe_statistics(curve_peaks, basename, conditions, morphologies,
               test_type="Peaks", filename=filename,
               ylabel="Curvedness (1/nm)")
    safe_ks_statistics(curvature_lists, all_areas_curve, ns_curve, conditions,
                  morphologies, f"{feature} curvedness",
                  filename=f"{feature}_curvedness_ks.csv")

##############################################################################
# 7. Intra/Inter-feature Spacing
##############################################################################
print("Intra/Inter-feature Spacing")
for feature in ["crista", "junction", "IBM", "IMM"]:
    basename_close = f"Intra-{feature} Spacing"
    basename_far = f"Inter-{feature} Spacing"
    filename_close = f"intra{feature}_spacing_violin.csv"
    filename_far = f"inter{feature}_spacing_violin.csv"
    close_peaks = [[], [], [], [], []]
    far_peaks = [[], [], [], [], []]
    ns_sp = [0, 0, 0, 0, 0]
    close_lists = [[], [], [], [], []]
    far_lists = [[], [], [], [], []]
    area_lists = [[], [], [], [], []]

    for experiment, idx, filter_fn in groups:
        for name, tomogram in experiment.tomograms.items():
            if not filter_fn(name):
                continue
            if not tomogram.has_key("IMM"):
                continue
            imm = tomogram["IMM"]
            if "OMM_dist" not in imm.columns:
                continue
            ns_sp[idx] += 1
            if feature == 'IBM':
                imm = imm[imm["OMM_dist"] < junction_minimum]
            elif feature == 'crista':
                imm = imm[imm["OMM_dist"] > junction_maximum]
            elif feature == 'junction':
                imm = imm[imm["OMM_dist"] < junction_maximum]
                imm = imm[imm["OMM_dist"] > junction_minimum]
            imm = imm[imm["self_id_min"] != -1]
            if len(imm) == 0:
                continue
            close_peaks[idx].append(
                weighted_histogram_peak(imm["self_dist_min"], imm["area"], 100, [10, 40]))
            far_peaks[idx].append(
                weighted_histogram_peak(imm["self_dist_far"], imm["area"], 100, [20, 200]))
            close_lists[idx].extend(imm["self_dist_min"])
            far_lists[idx].extend(imm["self_dist_far"])
            area_lists[idx].extend(imm["area"])
            histogram([imm["self_dist_min"]], [imm["area"]], [name],
                      f"Intra{feature} spacing ({name})", "Distance (nm)",
                      filename=f"permito/intra{feature}_{name}.svg",
                      figsize=(4, 3), legend=False)
            try:
                histogram([imm["self_dist_far"]], [imm["area"]], [name],
                          f"Inter{feature} spacing ({name})", "Distance (nm)",
                          filename=f"permito/inter{feature}_{name}.svg",
                          figsize=(4, 3), legend=False)
            except:
                print(f"No self dist far for {name}")

    norm_area_lists = [list(np.array(a) / sum(a)) if sum(a) > 0 else a
                       for a in area_lists]
    all_areas_sp = [sum(a) for a in area_lists]
    safe_histogram(close_lists, norm_area_lists, labels,
              title=f"Intra-{feature} spacing",
              xlabel="Distance (nm)", bins=50, range=[10, 40],
              filename=f"{feature}_close_intra.svg", vlines=True)
    safe_histogram(far_lists, norm_area_lists, labels,
              title=f"Inter-{feature} spacing",
              xlabel="Distance (nm)", bins=50, range=[20, 100],
              filename=f"{feature}_far_intra.svg", vlines=True)
    safe_statistics(close_peaks, basename_close, conditions, morphologies,
               test_type="Peaks", ylabel="Distance (nm)",
               filename=filename_close)
    safe_ks_statistics(close_lists, all_areas_sp, ns_sp, conditions, morphologies,
                  basename=f"Intra{feature} spacing",
                  filename=f"intra{feature}_spacing_ks.csv")
    safe_statistics(far_peaks, basename_far, conditions, morphologies,
               test_type="Peaks", ylabel="Distance (nm)",
               filename=filename_far)
    safe_ks_statistics(far_lists, all_areas_sp, ns_sp, conditions, morphologies,
                  basename=f"Inter{feature} spacing",
                  filename=f"inter{feature}_spacing_ks.csv")

##############################################################################
# 8. OMM Curvedness
##############################################################################
print("OMM Curvedness")
curve_peaks = [[], [], [], [], []]
curvature_lists = [[], [], [], [], []]
area_lists = [[], [], [], [], []]
ns_omm = [0, 0, 0, 0, 0]

for experiment, idx, filter_fn in groups:
    for name, tomogram in experiment.tomograms.items():
        if not filter_fn(name):
            continue
        if not tomogram.has_key("OMM"):
            continue
        ns_omm[idx] += 1
        omm = tomogram["OMM"]
        curvature_lists[idx].extend(omm["curvedness_VV"])
        curve_peaks[idx].append(
            weighted_histogram_peak(omm["curvedness_VV"], omm["area"], 100, [0, 0.1]))
        area_lists[idx].extend(omm["area"])
        histogram([omm["curvedness_VV"]], [omm["area"]], [name],
                  title=f"OMM Curvature ({name})", xlabel="Curvature (1/nm)",
                  bins=50, range=[5e-4, 2e-1],
                  filename=f"permito/OMM_curvature_{name}_xlog.svg",
                  logx=True, legend=False)

norm_area_lists = [list(np.array(a) / sum(a)) if sum(a) > 0 else a
                   for a in area_lists]
all_areas_omm = [sum(a) for a in area_lists]
safe_histogram(curvature_lists, norm_area_lists, labels,
          title="OMM curvedness", xlabel="Curvedness (1/nm)",
          bins=50, range=[5e-4, 2e-1],
          filename="OMM_curvedness_xlog.svg", logx=True)
safe_histogram(curvature_lists, norm_area_lists, labels,
          title="OMM curvedness", xlabel="Curvedness (1/nm)",
          bins=50, range=[0, 0.1],
          filename="OMM_curvedness.svg", logx=False)
safe_statistics(curve_peaks, "OMM curvedness", conditions, morphologies,
           test_type="Peaks", filename="curvedness_OMM_violin.csv",
           ylabel="Curvedness (1/nm)")
safe_ks_statistics(curvature_lists, all_areas_omm, ns_omm, conditions, morphologies,
              "OMM Curvedness", filename="OMM_curvedness_ks.csv")

##############################################################################
# 9. Verticality
##############################################################################
print("Verticality")
for feature in ['IMM', 'IBM', 'cristae', 'junctions']:
    vert_stds = [[], [], [], [], []]
    ns_vert = [0, 0, 0, 0, 0]
    all_areas_vert = [[], [], [], [], []]
    angle_lists = [[], [], [], [], []]
    area_lists = [[], [], [], [], []]
    basename = f"Orientation of {feature} relative to the growth plane"
    filename_stds = f"{feature}_verticality_stds_violin.csv"

    for experiment, idx, filter_fn in groups:
        for name, tomogram in experiment.tomograms.items():
            if not filter_fn(name):
                continue
            if not tomogram.has_key("IMM"):
                continue
            imm = tomogram["IMM"]
            if "OMM_dist" not in imm.columns:
                continue
            ns_vert[idx] += 1
            if feature == 'IBM':
                imm = imm[imm["OMM_dist"] < junction_minimum]
            elif feature == 'cristae':
                imm = imm[imm["OMM_dist"] > junction_maximum]
            elif feature == 'junctions':
                imm = imm[imm["OMM_dist"] < junction_maximum]
                imm = imm[imm["OMM_dist"] > junction_minimum]
            if len(imm) == 0:
                continue
            z = imm["n_v_z"]
            vert = 90 - np.abs(np.arccos(z) * 180 / np.pi - 90)
            angle_lists[idx].extend(vert)
            area_lists[idx].extend(imm["area"])
            all_areas_vert[idx].append(sum(imm["area"]))
            vert_stds[idx].append(np.std(vert))
            histogram([vert], [imm["area"]], [name],
                      f"{feature} verticality ({name})", "Angle (deg)",
                      filename=f"permito/{feature}_verticality_{name}.svg",
                      figsize=(4, 3), legend=False)

    norm_area_lists = [list(np.array(a) / sum(a)) if sum(a) > 0 else a
                       for a in area_lists]
    safe_histogram(angle_lists, norm_area_lists, labels,
              title=f"{feature[0].upper() + feature[1:]}-growth plane angle",
              xlabel="Angle (deg)", bins=60, range=[0, 90],
              filename=f"{feature}_verticality.svg")
    safe_statistics(vert_stds, basename, conditions, morphologies,
               test_type="STD",
               ylabel="Standard Deviation of Angle (deg)",
               filename=filename_stds)
    safe_ks_statistics(angle_lists, [sum(a) for a in all_areas_vert],
                  ns_vert, conditions, morphologies,
                  basename="Verticality",
                  filename=f"{feature}_verticality_ks.csv")

##############################################################################
# 10. ER Curvedness
##############################################################################
print("ER Curvedness")
curve_peaks = [[], [], [], [], []]
curvature_lists = [[], [], [], [], []]
area_lists = [[], [], [], [], []]
ns_er = [0, 0, 0, 0, 0]

for experiment, idx, filter_fn in groups:
    for name, tomogram in experiment.tomograms.items():
        if not filter_fn(name):
            continue
        if not tomogram.has_key("ER"):
            continue
        ns_er[idx] += 1
        er = tomogram["ER"]
        curvature_lists[idx].extend(er["curvedness_VV"])
        curve_peaks[idx].append(
            weighted_histogram_peak(er["curvedness_VV"], er["area"], 100, [0, 0.1]))
        area_lists[idx].extend(er["area"])
        histogram([er["curvedness_VV"]], [er["area"]], [name],
                  title=f"ER Curvature ({name})", xlabel="Curvature (1/nm)",
                  bins=50, range=[5e-4, 2e-1],
                  filename=f"permito/ER_curvature_{name}_xlog.svg",
                  logx=True, legend=False)

norm_area_lists = [list(np.array(a) / sum(a)) if sum(a) > 0 else a
                   for a in area_lists]
all_areas_er = [sum(a) for a in area_lists]
safe_histogram(curvature_lists, norm_area_lists, labels,
          title="ER curvedness", xlabel="Curvedness (1/nm)",
          bins=50, range=[5e-4, 2e-1],
          filename="ER_curvedness_xlog.svg", logx=True)
safe_histogram(curvature_lists, norm_area_lists, labels,
          title="ER curvedness", xlabel="Curvedness (1/nm)",
          bins=50, range=[0, 0.1],
          filename="ER_curvedness.svg", logx=False)
safe_statistics(curve_peaks, "ER curvedness", conditions, morphologies,
           test_type="Peaks", filename="curvedness_ER_violin.csv",
           ylabel="Curvedness (1/nm)")
safe_ks_statistics(curvature_lists, all_areas_er, ns_er, conditions, morphologies,
              "ER Curvedness", filename="ER_curvedness_ks.csv")

##############################################################################
# 11. IMM-OMM Relative Angle
##############################################################################
print("IMM-OMM Relative Angle")
for feature in ['IMM', 'IBM', 'cristae', 'junctions']:
    vert_stds = [[], [], [], [], []]
    ns_angle = [0, 0, 0, 0, 0]
    all_areas_angle = [[], [], [], [], []]
    angle_lists = [[], [], [], [], []]
    area_lists = [[], [], [], [], []]
    basename = f"{feature}-OMM Angle"
    filename_stds = f"{feature}_omm_angle_stds_violin.csv"

    for experiment, idx, filter_fn in groups:
        for name, tomogram in experiment.tomograms.items():
            if not filter_fn(name):
                continue
            if not tomogram.has_key("IMM"):
                continue
            if not tomogram.has_key("OMM"):
                continue
            ns_angle[idx] += 1
            imm = tomogram["IMM"]
            omm = tomogram["OMM"]
            if "OMM_dist" not in imm.columns:
                continue
            if "OMM_neighbor_index" not in imm.columns:
                continue
            if feature == 'IBM':
                imm = imm[imm["OMM_dist"] < junction_minimum]
            elif feature == 'cristae':
                imm = imm[imm["OMM_dist"] > junction_maximum]
            elif feature == 'junctions':
                imm = imm[imm["OMM_dist"] < junction_maximum]
                imm = imm[imm["OMM_dist"] > junction_minimum]
            if len(imm) == 0:
                continue
            a_x = imm["n_v_x"]
            a_y = imm["n_v_y"]
            a_z = imm["n_v_z"]
            b_x = omm["n_v_x"].values[imm["OMM_neighbor_index"].values.astype(int)]
            b_y = omm["n_v_y"].values[imm["OMM_neighbor_index"].values.astype(int)]
            b_z = omm["n_v_z"].values[imm["OMM_neighbor_index"].values.astype(int)]
            a_vec = np.array([a_x, a_y, a_z]).transpose()
            b_vec = np.array([b_x, b_y, b_z]).transpose()
            ang = [np.arccos(np.abs(np.dot(a_vec[i], b_vec[i]))) * 180 / np.pi
                   for i in range(len(imm))]
            angle_lists[idx].extend(ang)
            area_lists[idx].extend(imm["area"])
            all_areas_angle[idx].append(sum(imm["area"]))
            vert_stds[idx].append(np.std(ang))
            histogram([ang], [imm["area"]], [name],
                      f"{feature}-OMM Angle ({name})", "Angle (deg)",
                      filename=f"permito/{feature}_omm_angle_{name}.svg",
                      figsize=(4, 3), legend=False)

    norm_area_lists = [list(np.array(a) / sum(a)) if sum(a) > 0 else a
                       for a in area_lists]
    safe_histogram(angle_lists, norm_area_lists, labels,
              title=f"{feature[0].upper() + feature[1:]}-OMM angle",
              xlabel="Angle (deg)", bins=60, range=[0, 90],
              filename=f"{feature}_omm_angle.svg")
    safe_statistics(vert_stds, basename, conditions, morphologies,
               test_type="STD",
               ylabel="Standard Deviation of Angle (deg)",
               filename=filename_stds)
    safe_ks_statistics(angle_lists, [sum(a) for a in all_areas_angle],
                  ns_angle, conditions, morphologies,
                  basename=f"{feature}-OMM Angle",
                  filename=f"{feature}_omm_angle_ks.csv")

##############################################################################
# 12. OMM Intercomponent Distance (constriction analysis)
##############################################################################
print("OMM Intercomponent Distance")
omm_distance_data = [[], [], [], [], []]
omm_areas_ic = [[], [], [], [], []]
# Per-tomogram data for confidence band computation
omm_distance_per_tomo = [[] for _ in range(5)]  # list of lists of arrays
omm_areas_per_tomo = [[] for _ in range(5)]

for experiment, idx, filter_fn in groups:
    for name, tomogram in experiment.tomograms.items():
        if not filter_fn(name):
            continue
        if not tomogram.has_key("OMM"):
            continue
        omm = tomogram["OMM"]
        if "OMM_intercomponent_dist" not in omm.columns:
            continue
        # Filter out inf values
        finite_mask = np.isfinite(omm.OMM_intercomponent_dist)
        tomo_dists = omm.OMM_intercomponent_dist[finite_mask].values
        tomo_areas = omm.area[finite_mask].values
        omm_distance_data[idx].extend(tomo_dists.tolist())
        omm_areas_ic[idx].extend(tomo_areas.tolist())
        if len(tomo_dists) > 0:
            omm_distance_per_tomo[idx].append(tomo_dists)
            omm_areas_per_tomo[idx].append(tomo_areas)

safe_histogram(omm_distance_data, omm_areas_ic, labels,
          "OMM intercomponent distances",
          xlabel="OMM Intercomponent Distance (nm)",
          bins=50, range=[15, 200], logx=False, figsize=(6, 4),
          vlines=True, legend=True, color_offset=0,
          filename="omm_intercomponent_distances.svg")

##############################################################################
# 12a. Cumulative Distribution of OMM Area by Intercomponent Distance
##############################################################################
print("Cumulative Distribution of OMM Area by Constriction Distance")
fig, ax = plt.subplots(figsize=(6, 4))
for idx, (dists, areas, label) in enumerate(zip(omm_distance_data, omm_areas_ic, labels)):
    if len(dists) == 0:
        continue
    # Sort by distance
    sorted_indices = np.argsort(dists)
    sorted_dists = np.array(dists)[sorted_indices]
    sorted_areas = np.array(areas)[sorted_indices]
    # Compute cumulative area
    cumulative_area = np.cumsum(sorted_areas)
    cumulative_fraction = cumulative_area / cumulative_area[-1]
    # Plot
    ax.plot(sorted_dists, cumulative_fraction, color=colors[idx],
            linewidth=2, label=conditions[idx])

ax.set_xlabel("OMM Intercomponent Distance (nm)")
ax.set_ylabel("Cumulative Fraction of OMM Area")
ax.set_title("Cumulative Distribution of OMM Area by Constriction Distance")
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_xlim(15, 200)
plt.tight_layout()
fig.savefig("omm_cumulative_dist_by_constriction.svg", bbox_inches='tight')
fig.savefig("omm_cumulative_dist_by_constriction.png", bbox_inches='tight')
plt.close(fig)

##############################################################################
# 12a-ii. Area-Weighted KDE (non-cumulative density) of OMM Intercomponent Dist
##############################################################################
print("Area-Weighted KDE of OMM Intercomponent Distance")
fig, ax = plt.subplots(figsize=(6, 4))
x_eval = np.linspace(15, 200, 500)
for idx, (dists, areas, label) in enumerate(zip(omm_distance_data, omm_areas_ic, labels)):
    if len(dists) < 2:
        continue
    d = np.array(dists)
    w = np.array(areas)
    # Filter to plot range for KDE fitting
    mask = (d >= 10) & (d <= 210)
    d = d[mask]
    w = w[mask]
    if len(d) < 2:
        continue
    # Area-weighted KDE
    kde = gaussian_kde(d, weights=w, bw_method='scott')
    density = kde(x_eval)
    ax.plot(x_eval, density, color=colors[idx], linewidth=2, label=conditions[idx])
    ax.fill_between(x_eval, density, color=colors_light[idx])
    ax.axvline(x_eval[np.argmax(density)], linestyle="--",
               color=colors[idx], linewidth=1)

ax.set_xlabel("OMM Intercomponent Distance (nm)")
ax.set_ylabel("Area-Weighted Density")
ax.set_title("Area-Weighted Density of OMM Intercomponent Distance")
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_xlim(15, 200)
plt.tight_layout()
fig.savefig("omm_kde_by_constriction.svg", bbox_inches='tight')
fig.savefig("omm_kde_by_constriction.png", bbox_inches='tight')
plt.close(fig)

##############################################################################
# 12a-iii. ECDF with Per-Tomogram 95% Confidence Bands
##############################################################################
print("ECDF with 95% Confidence Bands from Individual Surfaces")
fig, ax = plt.subplots(figsize=(6, 4))
x_eval_ecdf = np.linspace(15, 200, 500)

for idx in range(len(labels)):
    dists = omm_distance_data[idx]
    areas = omm_areas_ic[idx]
    if len(dists) == 0:
        continue

    # Plot pooled ECDF (same as 12a)
    sorted_indices = np.argsort(dists)
    sorted_dists = np.array(dists)[sorted_indices]
    sorted_areas = np.array(areas)[sorted_indices]
    cumulative_area = np.cumsum(sorted_areas)
    cumulative_fraction = cumulative_area / cumulative_area[-1]
    ax.plot(sorted_dists, cumulative_fraction, color=colors[idx],
            linewidth=2, label=conditions[idx])

    # Compute per-tomogram ECDFs and find 95% bounds
    per_tomo_dists = omm_distance_per_tomo[idx]
    per_tomo_areas = omm_areas_per_tomo[idx]
    if len(per_tomo_dists) < 2:
        continue

    # Evaluate each tomogram's ECDF at common x points
    tomo_ecdfs = []
    for t_dists, t_areas in zip(per_tomo_dists, per_tomo_areas):
        si = np.argsort(t_dists)
        sd = t_dists[si]
        sa = t_areas[si]
        ca = np.cumsum(sa)
        cf = ca / ca[-1]
        # Interpolate to common x grid
        ecdf_interp = np.interp(x_eval_ecdf, sd, cf, left=0.0, right=1.0)
        tomo_ecdfs.append(ecdf_interp)

    tomo_ecdfs = np.array(tomo_ecdfs)
    lower = np.percentile(tomo_ecdfs, 2.5, axis=0)
    upper = np.percentile(tomo_ecdfs, 97.5, axis=0)

    band_color = list(colors[idx][:3]) + [0.15]
    ax.fill_between(x_eval_ecdf, lower, upper, color=band_color)

ax.set_xlabel("OMM Intercomponent Distance (nm)")
ax.set_ylabel("Cumulative Fraction of OMM Area")
ax.set_title("ECDF with 95% Bounds from Individual Surfaces")
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_xlim(15, 200)
plt.tight_layout()
fig.savefig("omm_ecdf_with_bounds.svg", bbox_inches='tight')
fig.savefig("omm_ecdf_with_bounds.png", bbox_inches='tight')
plt.close(fig)

##############################################################################
# 12a-iv. ECDF with Per-Tomogram Quartile Bounds (IQR)
##############################################################################
print("ECDF with Quartile Bounds from Individual Surfaces")
fig, ax = plt.subplots(figsize=(6, 4))

for idx in range(len(labels)):
    dists = omm_distance_data[idx]
    areas = omm_areas_ic[idx]
    if len(dists) == 0:
        continue

    sorted_indices = np.argsort(dists)
    sorted_dists = np.array(dists)[sorted_indices]
    sorted_areas = np.array(areas)[sorted_indices]
    cumulative_area = np.cumsum(sorted_areas)
    cumulative_fraction = cumulative_area / cumulative_area[-1]
    ax.plot(sorted_dists, cumulative_fraction, color=colors[idx],
            linewidth=2, label=conditions[idx])

    per_tomo_dists = omm_distance_per_tomo[idx]
    per_tomo_areas = omm_areas_per_tomo[idx]
    if len(per_tomo_dists) < 2:
        continue

    tomo_ecdfs = []
    for t_dists, t_areas in zip(per_tomo_dists, per_tomo_areas):
        si = np.argsort(t_dists)
        sd = t_dists[si]
        sa = t_areas[si]
        ca = np.cumsum(sa)
        cf = ca / ca[-1]
        ecdf_interp = np.interp(x_eval_ecdf, sd, cf, left=0.0, right=1.0)
        tomo_ecdfs.append(ecdf_interp)

    tomo_ecdfs = np.array(tomo_ecdfs)
    lower = np.percentile(tomo_ecdfs, 25, axis=0)
    upper = np.percentile(tomo_ecdfs, 75, axis=0)

    band_color = list(colors[idx][:3]) + [0.25]
    ax.fill_between(x_eval_ecdf, lower, upper, color=band_color)

ax.set_xlabel("OMM Intercomponent Distance (nm)")
ax.set_ylabel("Cumulative Fraction of OMM Area")
ax.set_title("ECDF with Quartile Bounds from Individual Surfaces")
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_xlim(15, 200)
plt.tight_layout()
fig.savefig("omm_ecdf_with_quartiles.svg", bbox_inches='tight')
fig.savefig("omm_ecdf_with_quartiles.png", bbox_inches='tight')
plt.close(fig)

##############################################################################
# 12b. Scatter Regression: IMM-OMM Distance vs OMM Intercomponent Distance
##############################################################################
print("Scatter Regression: IMM-OMM Distance vs OMM Intercomponent Distance")
# Collect paired data for each condition
imm_omm_dist_data = [[], [], [], [], []]
omm_intercomp_dist_data = [[], [], [], [], []]
paired_areas_data = [[], [], [], [], []]

for experiment, idx, filter_fn in groups:
    for name, tomogram in experiment.tomograms.items():
        if not filter_fn(name):
            continue
        if not tomogram.has_key("OMM"):
            continue
        if not tomogram.has_key("IMM"):
            continue
        omm = tomogram["OMM"]
        if "IMM_dist" not in omm.columns or "OMM_intercomponent_dist" not in omm.columns:
            continue

        # Filter to only include points with valid data for both measurements
        valid_mask = (np.isfinite(omm.IMM_dist) &
                     np.isfinite(omm.OMM_intercomponent_dist) &
                     np.isfinite(omm.area))

        imm_omm_dist_data[idx].extend(omm.IMM_dist[valid_mask].tolist())
        omm_intercomp_dist_data[idx].extend(omm.OMM_intercomponent_dist[valid_mask].tolist())
        paired_areas_data[idx].extend(omm.area[valid_mask].tolist())

# Create scatter plots with regression
scatter_regression(
    omm_intercomp_dist_data, imm_omm_dist_data, paired_areas_data,
    labels,
    xlabel="OMM Intercomponent Distance (nm)",
    ylabel="IMM-OMM Distance (nm)",
    title_prefix="IMM-OMM vs Constriction",
    filename="scatter_imm_vs_constriction.svg",
    xlim=(0, 300), ylim=(5, 30),
    show_stats=True, alpha=0.2, s=0.5
)

##############################################################################
# 12c. IMM-OMM Distance by Constriction Category
##############################################################################
print("IMM-OMM Distance by Constriction Category")
# Close constrictions: OMM_intercomponent_dist < 75 nm
close_imm_dists = [[], [], [], [], []]
close_imm_areas = [[], [], [], [], []]
# Medium constrictions: 75 <= OMM_intercomponent_dist < 150 nm
medium_imm_dists = [[], [], [], [], []]
medium_imm_areas = [[], [], [], [], []]
# Non-constriction: OMM_intercomponent_dist > 200 nm
nonconstriction_imm_dists = [[], [], [], [], []]
nonconstriction_imm_areas = [[], [], [], [], []]

for experiment, idx, filter_fn in groups:
    for name, tomogram in experiment.tomograms.items():
        if not filter_fn(name):
            continue
        if not tomogram.has_key("OMM"):
            continue
        if not tomogram.has_key("IMM"):
            continue
        omm = tomogram["OMM"]
        if "IMM_dist" not in omm.columns:
            continue
        if "OMM_intercomponent_dist" not in omm.columns:
            continue
        finite_mask = np.isfinite(omm.OMM_intercomponent_dist)
        omm_valid = omm[finite_mask]
        omm_close = omm_valid[omm_valid.OMM_intercomponent_dist < CLOSE_CONSTRICTION_MAX]
        omm_medium = omm_valid[(omm_valid.OMM_intercomponent_dist >= CLOSE_CONSTRICTION_MAX) &
                               (omm_valid.OMM_intercomponent_dist < MEDIUM_CONSTRICTION_MAX)]
        omm_noncon = omm_valid[omm_valid.OMM_intercomponent_dist > MEDIUM_CONSTRICTION_MAX]
        close_imm_dists[idx].extend(omm_close.IMM_dist.tolist())
        close_imm_areas[idx].extend(omm_close.area.tolist())
        medium_imm_dists[idx].extend(omm_medium.IMM_dist.tolist())
        medium_imm_areas[idx].extend(omm_medium.area.tolist())
        nonconstriction_imm_dists[idx].extend(omm_noncon.IMM_dist.tolist())
        nonconstriction_imm_areas[idx].extend(omm_noncon.area.tolist())

safe_histogram(close_imm_dists, close_imm_areas, labels,
          f"OMM-IMM distance at close constrictions (<{CLOSE_CONSTRICTION_MAX} nm)",
          xlabel="OMM-IMM Distance (nm)",
          filename="immdist_close_constrictions.svg", bins=100, range=[5, 25])
safe_histogram(medium_imm_dists, medium_imm_areas, labels,
          f"OMM-IMM distance at medium constrictions ({CLOSE_CONSTRICTION_MAX}-{MEDIUM_CONSTRICTION_MAX} nm)",
          xlabel="OMM-IMM Distance (nm)",
          filename="immdist_medium_constrictions.svg", bins=100, range=[5, 25])
safe_histogram(nonconstriction_imm_dists, nonconstriction_imm_areas, labels,
          f"OMM-IMM distance away from constrictions (>{MEDIUM_CONSTRICTION_MAX} nm)",
          xlabel="OMM-IMM Distance (nm)",
          filename="immdist_nonconstriction.svg", bins=100, range=[5, 25])

# Grouped violin plot: 5 conditions × 3 constriction categories
print("Grouped violin plot: IMM-OMM distance by constriction category")
from matplotlib.patches import Patch

n_groups = 5
n_cats = 3
cat_labels = [f"<{CLOSE_CONSTRICTION_MAX} nm",
              f"{CLOSE_CONSTRICTION_MAX}-{MEDIUM_CONSTRICTION_MAX} nm",
              f">{MEDIUM_CONSTRICTION_MAX} nm"]
group_width = 0.7
violin_width = group_width / n_cats

tick_positions = [g * 1.2 for g in range(n_groups)]

fig, ax = plt.subplots(figsize=(12, 5))
cat_alphas = [0.7, 0.45, 0.2]
cat_datasets = [close_imm_dists, medium_imm_dists, nonconstriction_imm_dists]

for c_idx, (cat_data, cat_label, alpha) in enumerate(zip(cat_datasets, cat_labels, cat_alphas)):
    cat_positions = []
    cat_valid_data = []
    cat_valid_colors = []
    for g in range(n_groups):
        if len(cat_data[g]) == 0:
            continue
        pos = g * 1.2 + (c_idx - 1) * violin_width
        cat_positions.append(pos)
        cat_valid_data.append(np.array(cat_data[g]))
        cat_valid_colors.append(colors[g])

    if len(cat_valid_data) == 0:
        continue
    parts = ax.violinplot(cat_valid_data, positions=cat_positions,
                          widths=violin_width * 0.9, showmedians=True,
                          showextrema=False)
    for i, pc in enumerate(parts['bodies']):
        pc.set_facecolor(list(cat_valid_colors[i][:3]) + [alpha])
        pc.set_edgecolor(cat_valid_colors[i])
        pc.set_linewidth(1)
    parts['cmedians'].set_color('black')

ax.axvline(x=1.8, color='lightgrey', linestyle='--', linewidth=1.5, zorder=0)
ax.set_xticks(tick_positions)
ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel("OMM-IMM Distance (nm)")
ax.set_ylim(5, 25)
ax.set_title("IMM-OMM Distance by Constriction Category")
ax.grid(True, alpha=0.3, axis='y')

legend_elements = [Patch(facecolor='gray', alpha=a, label=l)
                   for a, l in zip(cat_alphas, cat_labels)]
ax.legend(handles=legend_elements, loc='upper right', title="Constriction")

plt.tight_layout()
fig.savefig("immdist_violin_by_constriction.svg", bbox_inches='tight')
fig.savefig("immdist_violin_by_constriction.png", bbox_inches='tight')
plt.close(fig)

##############################################################################
# 12d. ER Contact Distance by Constriction Category
##############################################################################
print("ER Contact Distance by Constriction Category")
close_er_dists = [[], [], [], [], []]
close_er_areas = [[], [], [], [], []]
medium_er_dists = [[], [], [], [], []]
medium_er_areas = [[], [], [], [], []]
noncon_er_dists = [[], [], [], [], []]
noncon_er_areas = [[], [], [], [], []]

for experiment, idx, filter_fn in groups:
    for name, tomogram in experiment.tomograms.items():
        if not filter_fn(name):
            continue
        if not tomogram.has_key("OMM"):
            continue
        omm = tomogram["OMM"]
        if "ER_dist" not in omm.columns or "OMM_intercomponent_dist" not in omm.columns:
            continue
        finite_mask = np.isfinite(omm.OMM_intercomponent_dist) & np.isfinite(omm.ER_dist)
        omm_valid = omm[finite_mask]
        omm_close = omm_valid[omm_valid.OMM_intercomponent_dist < CLOSE_CONSTRICTION_MAX]
        omm_medium = omm_valid[(omm_valid.OMM_intercomponent_dist >= CLOSE_CONSTRICTION_MAX) &
                               (omm_valid.OMM_intercomponent_dist < MEDIUM_CONSTRICTION_MAX)]
        omm_noncon = omm_valid[omm_valid.OMM_intercomponent_dist > MEDIUM_CONSTRICTION_MAX]
        close_er_dists[idx].extend(omm_close.ER_dist.tolist())
        close_er_areas[idx].extend(omm_close.area.tolist())
        medium_er_dists[idx].extend(omm_medium.ER_dist.tolist())
        medium_er_areas[idx].extend(omm_medium.area.tolist())
        noncon_er_dists[idx].extend(omm_noncon.ER_dist.tolist())
        noncon_er_areas[idx].extend(omm_noncon.area.tolist())

safe_histogram(close_er_dists, close_er_areas, labels,
          f"ER contact distance at close constrictions (<{CLOSE_CONSTRICTION_MAX} nm)",
          xlabel="ER Distance (nm)",
          filename="erdist_close_constrictions.svg", bins=100, range=[0, 100])
safe_histogram(medium_er_dists, medium_er_areas, labels,
          f"ER contact distance at medium constrictions ({CLOSE_CONSTRICTION_MAX}-{MEDIUM_CONSTRICTION_MAX} nm)",
          xlabel="ER Distance (nm)",
          filename="erdist_medium_constrictions.svg", bins=100, range=[0, 100])
safe_histogram(noncon_er_dists, noncon_er_areas, labels,
          f"ER contact distance away from constrictions (>{MEDIUM_CONSTRICTION_MAX} nm)",
          xlabel="ER Distance (nm)",
          filename="erdist_nonconstriction.svg", bins=100, range=[0, 100])

# Grouped violin plot: ER contact distance
print("Grouped violin plot: ER contact distance by constriction category")
fig, ax = plt.subplots(figsize=(12, 5))
er_cat_datasets = [close_er_dists, medium_er_dists, noncon_er_dists]

for c_idx, (cat_data, cat_label, alpha) in enumerate(zip(er_cat_datasets, cat_labels, cat_alphas)):
    cat_positions = []
    cat_valid_data = []
    cat_valid_colors = []
    for g in range(n_groups):
        if len(cat_data[g]) == 0:
            continue
        pos = g * 1.2 + (c_idx - 1) * violin_width
        cat_positions.append(pos)
        cat_valid_data.append(np.array(cat_data[g]))
        cat_valid_colors.append(colors[g])

    if len(cat_valid_data) == 0:
        continue
    parts = ax.violinplot(cat_valid_data, positions=cat_positions,
                          widths=violin_width * 0.9, showmedians=True,
                          showextrema=False)
    for i, pc in enumerate(parts['bodies']):
        pc.set_facecolor(list(cat_valid_colors[i][:3]) + [alpha])
        pc.set_edgecolor(cat_valid_colors[i])
        pc.set_linewidth(1)
    parts['cmedians'].set_color('black')

ax.axvline(x=1.8, color='lightgrey', linestyle='--', linewidth=1.5, zorder=0)
ax.set_xticks(tick_positions)
ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel("ER Distance (nm)")
ax.set_ylim(0, 100)
ax.set_title("ER Contact Distance by Constriction Category")
ax.grid(True, alpha=0.3, axis='y')

legend_elements = [Patch(facecolor='gray', alpha=a, label=l)
                   for a, l in zip(cat_alphas, cat_labels)]
ax.legend(handles=legend_elements, loc='upper right', title="Constriction")

plt.tight_layout()
fig.savefig("erdist_violin_by_constriction.svg", bbox_inches='tight')
fig.savefig("erdist_violin_by_constriction.png", bbox_inches='tight')
plt.close(fig)

##############################################################################
# 12e. ER Contact Site Area by Constriction Category
##############################################################################
print("ER Contact Site Area by Constriction Category")
close_er_contact_area = [[], [], [], [], []]
medium_er_contact_area = [[], [], [], [], []]
noncon_er_contact_area = [[], [], [], [], []]

for experiment, idx, filter_fn in groups:
    for name, tomogram in experiment.tomograms.items():
        if not filter_fn(name):
            continue
        if not tomogram.has_key("OMM"):
            continue
        omm = tomogram["OMM"]
        if "ER_dist" not in omm.columns or "OMM_intercomponent_dist" not in omm.columns:
            continue
        finite_mask = np.isfinite(omm.OMM_intercomponent_dist) & np.isfinite(omm.ER_dist)
        omm_valid = omm[finite_mask]
        omm_close = omm_valid[omm_valid.OMM_intercomponent_dist < CLOSE_CONSTRICTION_MAX]
        omm_medium = omm_valid[(omm_valid.OMM_intercomponent_dist >= CLOSE_CONSTRICTION_MAX) &
                               (omm_valid.OMM_intercomponent_dist < MEDIUM_CONSTRICTION_MAX)]
        omm_noncon = omm_valid[omm_valid.OMM_intercomponent_dist > MEDIUM_CONSTRICTION_MAX]
        # ER contact = triangles within ER_CONTACT_THRESHOLD
        close_contact = omm_close[omm_close.ER_dist < ER_CONTACT_THRESHOLD]
        medium_contact = omm_medium[omm_medium.ER_dist < ER_CONTACT_THRESHOLD]
        noncon_contact = omm_noncon[omm_noncon.ER_dist < ER_CONTACT_THRESHOLD]
        close_er_contact_area[idx].append(close_contact.area.sum() if len(close_contact) > 0 else 0)
        medium_er_contact_area[idx].append(medium_contact.area.sum() if len(medium_contact) > 0 else 0)
        noncon_er_contact_area[idx].append(noncon_contact.area.sum() if len(noncon_contact) > 0 else 0)

# Grouped violin plot: ER contact site area
print("Grouped violin plot: ER contact site area by constriction category")
fig, ax = plt.subplots(figsize=(12, 5))
er_area_cat_datasets = [close_er_contact_area, medium_er_contact_area, noncon_er_contact_area]

for c_idx, (cat_data, cat_label, alpha) in enumerate(zip(er_area_cat_datasets, cat_labels, cat_alphas)):
    cat_positions = []
    cat_valid_data = []
    cat_valid_colors = []
    for g in range(n_groups):
        if len(cat_data[g]) == 0:
            continue
        pos = g * 1.2 + (c_idx - 1) * violin_width
        cat_positions.append(pos)
        cat_valid_data.append(np.array(cat_data[g]) / 1000000)  # convert to um^2
        cat_valid_colors.append(colors[g])

    if len(cat_valid_data) == 0:
        continue
    parts = ax.violinplot(cat_valid_data, positions=cat_positions,
                          widths=violin_width * 0.9, showmedians=True,
                          showextrema=False)
    for i, pc in enumerate(parts['bodies']):
        pc.set_facecolor(list(cat_valid_colors[i][:3]) + [alpha])
        pc.set_edgecolor(cat_valid_colors[i])
        pc.set_linewidth(1)
    parts['cmedians'].set_color('black')

ax.axvline(x=1.8, color='lightgrey', linestyle='--', linewidth=1.5, zorder=0)
ax.set_xticks(tick_positions)
ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel("ER Contact Site Area (um^2)")
ax.set_title(f"ER Contact Site Area (<{ER_CONTACT_THRESHOLD} nm) by Constriction Category")
ax.grid(True, alpha=0.3, axis='y')

legend_elements = [Patch(facecolor='gray', alpha=a, label=l)
                   for a, l in zip(cat_alphas, cat_labels)]
ax.legend(handles=legend_elements, loc='upper right', title="Constriction")

plt.tight_layout()
fig.savefig("er_contact_area_violin_by_constriction.svg", bbox_inches='tight')
fig.savefig("er_contact_area_violin_by_constriction.png", bbox_inches='tight')
plt.close(fig)

##############################################################################
# 12f. Tightest Constriction Distance (per-tomogram minimum OMM intercomponent
#      distance). This is threshold-independent, so it is computed once here
#      rather than (redundantly) inside the per-threshold loop below.
##############################################################################
print("Tightest Constriction Distance (per-tomogram min OMM intercomponent distance)")
tightest_constriction_distances = [[], [], [], [], []]
for experiment, idx, filter_fn in groups:
    for name, tomogram in experiment.tomograms.items():
        if not filter_fn(name):
            continue
        if not tomogram.has_key("OMM"):
            continue
        omm = tomogram["OMM"]
        if "OMM_intercomponent_dist" not in omm.columns:
            continue
        finite = omm.OMM_intercomponent_dist[np.isfinite(omm.OMM_intercomponent_dist)]
        if len(finite) == 0:
            continue
        tightest_constriction_distances[idx].append(float(finite.min()))
safe_statistics(tightest_constriction_distances, "Tightest Constriction Distance",
           conditions, morphologies, test_type="median",
           filename="constriction_min_distance_violin.csv",
           ylabel="Min OMM Intercomponent Distance (nm)")

##############################################################################
# 13-15. Constriction Analysis at Multiple Thresholds
##############################################################################
for threshold in CONSTRICTION_THRESHOLDS:
    print(f"\nConstriction Analysis at {threshold} nm threshold")

    ##########################################################################
    # 13. Constriction Metrics (area, fraction, min distance, diameter)
    ##########################################################################
    print(f"  Constriction Metrics ({threshold} nm)")
    constriction_areas = [[], [], [], [], []]
    constriction_fractions = [[], [], [], [], []]
    constriction_diameters = [[], [], [], [], []]

    for experiment, idx, filter_fn in groups:
        for name, tomogram in experiment.tomograms.items():
            if not filter_fn(name):
                continue
            if not tomogram.has_key("OMM"):
                continue
            omm = tomogram["OMM"]
            if "OMM_intercomponent_dist" not in omm.columns:
                continue
            omm_area = sum(omm.area)
            constriction_area = omm[omm.OMM_intercomponent_dist < threshold].area.sum()
            constriction_areas[idx].append(constriction_area)
            constriction_fractions[idx].append(constriction_area / omm_area)
            constricted = omm[omm.OMM_intercomponent_dist < threshold]
            if len(constricted) > 0 and constricted.curvedness_VV.mean() > 0:
                constriction_diameters[idx].append(2 / constricted.curvedness_VV.mean())
            else:
                constriction_diameters[idx].append(float('nan'))

    safe_statistics(constriction_areas, f"Constriction Areas ({threshold}nm)", conditions, morphologies,
               test_type="median", filename=f"constriction_areas_{threshold}nm.csv",
               figsize=(5, 4), ylabel="Area (nm^2)")
    safe_statistics(constriction_fractions, f"Constriction Fractions ({threshold}nm)", conditions, morphologies,
               test_type="median", filename=f"constriction_fractions_{threshold}nm.csv",
               figsize=(5, 4), ylabel="Fraction")
    safe_statistics(constriction_diameters, f"Constriction Diameters ({threshold}nm)", conditions, morphologies,
               test_type="median", filename=f"constriction_diameters_{threshold}nm.csv",
               figsize=(5, 4), ylabel="Diameter (nm)")

    ##########################################################################
    # 13a. OMM-IMM Distance at Constriction Sites
    ##########################################################################
    print(f"  OMM-IMM Distance at Constrictions ({threshold} nm)")
    imm_constriction_peaks = [[], [], [], [], []]

    for experiment, idx, filter_fn in groups:
        for name, tomogram in experiment.tomograms.items():
            if not filter_fn(name):
                continue
            if not tomogram.has_key("OMM"):
                continue
            if not tomogram.has_key("IMM"):
                continue
            omm = tomogram["OMM"]
            if "IMM_dist" not in omm.columns:
                continue
            if "OMM_intercomponent_dist" not in omm.columns:
                continue
            finite_mask = np.isfinite(omm.OMM_intercomponent_dist)
            omm_finite = omm[finite_mask]
            constriction_omm = omm_finite[omm_finite.OMM_intercomponent_dist < threshold]
            if len(constriction_omm) == 0:
                continue
            imm_constriction_peaks[idx].append(
                weighted_histogram_peak(constriction_omm.IMM_dist,
                                        constriction_omm.area, 100, [5, 25]))

    safe_statistics(imm_constriction_peaks,
               f"OMM-IMM Distance at Constrictions ({threshold}nm)", conditions, morphologies,
               test_type="Peaks", filename=f"imm_omm_constriction_distance_{threshold}nm.csv",
               figsize=(5, 4), ylabel="Distance (nm)")

    ##########################################################################
    # 14. ER Contact at Constrictions
    ##########################################################################
    print(f"  ER Contact at Constrictions ({threshold} nm)")
    er_constriction_areas = [[], [], [], [], []]
    er_constriction_fractions = [[], [], [], [], []]
    er_constriction_distances = [[], [], [], [], []]

    for experiment, idx, filter_fn in groups:
        for name, tomogram in experiment.tomograms.items():
            if not filter_fn(name):
                continue
            if not tomogram.has_key("OMM"):
                continue
            if not tomogram.has_key("ER"):
                continue
            omm = tomogram["OMM"]
            if "ER_dist" not in omm.columns:
                continue
            if "OMM_intercomponent_dist" not in omm.columns:
                continue
            constriction_omm = omm[omm.OMM_intercomponent_dist < threshold]
            if len(constriction_omm) == 0:
                continue
            contact_omm = constriction_omm[constriction_omm.ER_dist < ER_CONTACT_THRESHOLD]
            contact_area = contact_omm.area.sum()
            er_constriction_areas[idx].append(contact_area)
            er_constriction_fractions[idx].append(contact_area / constriction_omm.area.sum())
            if len(contact_omm) > 0:
                er_constriction_distances[idx].append(min(contact_omm.ER_dist))
            else:
                er_constriction_distances[idx].append(float('nan'))

    safe_statistics(er_constriction_areas, f"ER Contact Areas ({threshold}nm)", conditions, morphologies,
               test_type="median", filename=f"er_constriction_areas_{threshold}nm.csv",
               figsize=(5, 4), ylabel="Area (nm^2)")
    safe_statistics(er_constriction_fractions, f"ER Contact Fractions ({threshold}nm)", conditions, morphologies,
               test_type="median", filename=f"er_constriction_fractions_{threshold}nm.csv",
               figsize=(5, 4), ylabel="Fraction")
    safe_statistics(er_constriction_distances, f"ER Contact Min Distances ({threshold}nm)", conditions, morphologies,
               test_type="median", filename=f"er_constriction_distances_{threshold}nm.csv",
               figsize=(5, 4), ylabel="Distance (nm)")

    ##########################################################################
    # 15. Vesicle Contact at Constrictions
    ##########################################################################
    print(f"  Vesicle Contact at Constrictions ({threshold} nm)")
    vesicle_constriction_areas = [[], [], [], [], []]
    vesicle_constriction_fractions = [[], [], [], [], []]
    vesicle_constriction_distances = [[], [], [], [], []]

    for experiment, idx, filter_fn in groups:
        for name, tomogram in experiment.tomograms.items():
            if not filter_fn(name):
                continue
            if not tomogram.has_key("OMM"):
                continue
            if not tomogram.has_key("Vesicle"):
                continue
            omm = tomogram["OMM"]
            if "Vesicle_dist" not in omm.columns:
                continue
            if "OMM_intercomponent_dist" not in omm.columns:
                continue
            constriction_omm = omm[omm.OMM_intercomponent_dist < threshold]
            if len(constriction_omm) == 0:
                continue
            contact_omm = constriction_omm[constriction_omm.Vesicle_dist < VESICLE_CONTACT_THRESHOLD]
            contact_area = contact_omm.area.sum()
            vesicle_constriction_areas[idx].append(contact_area)
            vesicle_constriction_fractions[idx].append(contact_area / constriction_omm.area.sum())
            if len(contact_omm) > 0:
                vesicle_constriction_distances[idx].append(min(contact_omm.Vesicle_dist))
            else:
                vesicle_constriction_distances[idx].append(float('nan'))

    safe_statistics(vesicle_constriction_areas, f"Vesicle Contact Areas ({threshold}nm)", conditions, morphologies,
               test_type="median", filename=f"vesicle_constriction_areas_{threshold}nm.csv",
               figsize=(5, 4), ylabel="Area (nm^2)")
    safe_statistics(vesicle_constriction_fractions, f"Vesicle Contact Fractions ({threshold}nm)", conditions, morphologies,
               test_type="median", filename=f"vesicle_constriction_fractions_{threshold}nm.csv",
               figsize=(5, 4), ylabel="Fraction")
    safe_statistics(vesicle_constriction_distances, f"Vesicle Contact Min Distances ({threshold}nm)", conditions, morphologies,
               test_type="median", filename=f"vesicle_constriction_distances_{threshold}nm.csv",
               figsize=(5, 4), ylabel="Distance (nm)")

print("Done! All outputs saved to", output_dir)
