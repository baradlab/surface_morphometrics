#! /usr/bin/env python
"""Violin plot comparing one feature across membrane classes, one point per tomogram.

A quick front end to the `compare_batch` engine: it builds a one-analysis study (a
`compare: classes` comparison of every class that carries the feature) and runs it, so
the numbers match `compare_batch` for the same settings.

For every tomogram and every class, the chosen area-weighted summary of the feature is
computed over that surface's triangles; each class becomes one violin of those
per-tomogram values. Classes whose surfaces do not carry the feature are skipped (e.g.
the IMM has no `IMM_dist` column), so `--feature IMM_dist` compares the classes that
measure distance to the IMM.

With --test, pairs of classes are tested and the plot gets significance stars. The
classes come from the same tomograms, so the tests are paired by default (Wilcoxon
signed-rank, paired t, and a paired permutation test); each pair uses the tomograms that
have both classes. `--unpaired` tests the classes as independent groups instead.
With --split-components each organelle is a point and the tests treat organelles as
independent; the intraclass correlation (ICC) per class says how far that holds.

Usage:
  morphometrics violin config.yml --feature IMM_dist
  morphometrics violin config.yml --feature curvedness_VV --statistic peak
  morphometrics violin config.yml --feature IMM_dist --test mwu
  morphometrics violin study.yml --feature curvedness_VV --condition Control --test mwu
"""

__author__ = "Benjamin Barad"
__email__ = "benjamin.barad@gmail.com"
__license__ = "GPLv3"

import os
from glob import glob

import click

from .config_utils import load_config
from .morphometrics_stats import CORRECTIONS
from .morphometrics_stats import SUMMARY_STATISTICS as STATISTICS
from .morphometrics_stats import summary_statistic  # noqa: F401 (re-exported)

TESTS = ("mwu", "ttest")


def collect_feature(config, feature, split_components=False,
                    component_column="component_number", filters=None,
                    include_tomograms=None, exclude_tomograms=None,
                    min_triangles=0, min_area=0.0):
    """Load every surface that carries `feature`.

    Returns (labels, records, diagnostics) where labels is the configured class order and
    records is a list of (label, unit, stratum, values, areas) with non-finite / zero-area
    triangles removed. `unit` is the point plotted; `stratum` is the tomogram it came
    from (for intraclass-correlation and nested tests). `diagnostics` reports the units
    that selection removed (see below).

    With `split_components`, each surface is split by its connected-component column
    (organelles) into one record per component (id > 0), so each organelle is a unit;
    the whole surface's tomogram remains the stratum. Otherwise the whole surface is
    one unit and the stratum is the tomogram.

    `filters` is a list of parsed clause dicts (see surface_filters.parse_filters):
    triangles are kept only where the applicable clauses hold, per class, before the
    feature is summarized. A surface left with no triangles is dropped as a unit.

    Unit selection (see surface_selection): `include_tomograms` / `exclude_tomograms` are
    name-or-glob lists choosing which tomograms load at all; `min_triangles` / `min_area`
    drop a surface or organelle that, after filtering, is too small to be a data point.

    `diagnostics` is a dict: `used_tomograms` / `excluded_tomograms` (by the include/
    exclude lists) and `dropped_units` (surviving-but-too-small units removed by the size
    thresholds).

    Collection is delegated to a groupless `dataset.Dataset` so the same filtering,
    selection, and parquet parse-cache back the violin and compare commands alike.
    """
    from .dataset import Dataset
    from .surface_selection import select_tomograms

    work_dir = config["work_dir"]
    radius_hit = config.get("curvature_measurements", {}).get("radius_hit", 9)
    labels = list(config["segmentation_values"].keys())
    all_tomograms = sorted(os.path.basename(f)[:-4] for f in glob(config["seg_dir"] + "*.mrc"))
    tomograms, excluded = select_tomograms(all_tomograms, include_tomograms, exclude_tomograms)

    stats_cfg = config.get("statistics", {}) or {}
    if not isinstance(stats_cfg, dict):
        stats_cfg = {}
    cache_dir = Dataset._resolve_cache_dir(stats_cfg.get("cache", False), work_dir)

    # groups={} on purpose: violin never uses tomogram metadata, so it must not fail on a
    # `groups:` block that happens to be present (and possibly mislabeled) in the config.
    ds = Dataset(work_dir, labels, tomograms, radius_hit=radius_hit, groups={},
                 cache_dir=cache_dir, excluded_tomograms=excluded)
    records, diagnostics = ds.collect_feature(
        feature, split_components=split_components, component_column=component_column,
        filters=filters, min_triangles=min_triangles, min_area=min_area)
    return labels, records, diagnostics


@click.command(name="violin")
@click.argument("configfile", type=click.Path(exists=True))
@click.option("-n", "--feature", required=True,
              help="Feature column to compare across classes (e.g. IMM_dist).")
@click.option("-s", "--statistic", type=click.Choice(STATISTICS), default="median",
              show_default=True,
              help="Per-tomogram area-weighted summary: mean, median, peak (histogram "
                   "peak, i.e. the mode), or std (within-surface spread / heterogeneity).")
@click.option("-c", "--class", "classes", multiple=True,
              help="Classes to plot (repeatable; default: every class with the feature).")
@click.option("--condition", default=None,
              help="Use only the tomograms in this bucket of GROUP (e.g. Control).")
@click.option("-g", "--group", default="condition", show_default=True,
              help="Group that --condition is a bucket of.")
@click.option("--bins", type=int, default=100, show_default=True,
              help="Histogram bins, used only by --statistic peak.")
@click.option("--range", "bin_range", type=(float, float), default=None,
              help="Min/max of the peak histogram (default: the feature's full range "
                   "across all surfaces, so peaks are comparable between classes).")
@click.option("-t", "--test", type=click.Choice(TESTS), default=None,
              help="Test pairs of classes and draw stars from the chosen test: 'mwu' "
                   "(Wilcoxon signed-rank when paired, Mann-Whitney U when unpaired) or "
                   "'ttest' (paired t / Welch). Every test is written to tests.csv.")
@click.option("--unpaired", is_flag=True, default=False,
              help="Test the classes as independent groups instead of pairing them by "
                   "tomogram (the behavior before 2.0.0b7).")
@click.option("--correction", type=click.Choice(CORRECTIONS), default="holm",
              show_default=True,
              help="Multiple-comparison correction across the class pairs of the plot "
                   "(each test separately). Stars use the adjusted p.")
@click.option("--filter", "filters", multiple=True,
              help="Keep only triangles matching [CLASS:]PROPERTY OP VALUE before "
                   "summarizing (repeatable, ANDed; OP in >= <= == != > <). E.g. "
                   "'IMM:OMM_dist>=20' isolates cristae; a range is two filters "
                   "('IMM:OMM_dist>=5' '...<=20'). Merged with config statistics.filters.")
@click.option("--include-tomograms", "include_tomograms", multiple=True,
              help="Only use tomograms whose name matches one of these names or glob "
                   "patterns (repeatable), e.g. 'TF*'. Merged with config "
                   "statistics.include_tomograms; empty means all tomograms.")
@click.option("--exclude-tomograms", "exclude_tomograms", multiple=True,
              help="Skip tomograms whose name matches one of these names or glob patterns "
                   "(repeatable), e.g. known-bad tomograms 'UF3'. Exclude wins over "
                   "include. Merged with config statistics.exclude_tomograms.")
@click.option("--min-triangles", type=int, default=0,
              help="Drop any surface/organelle left with fewer than this many triangles "
                   "after filtering (default: keep all). Overrides config "
                   "statistics.min_triangles when set.")
@click.option("--min-area", type=float, default=0.0,
              help="Drop any surface/organelle whose total post-filter area is below this "
                   "(default: keep all). Overrides config statistics.min_area when set.")
@click.option("--split-components", is_flag=True, default=False,
              help="One point per connected component (organelle) instead of per "
                   "tomogram. The tests then treat organelles as independent; the ICC "
                   "reported per class says whether they cluster by tomogram.")
@click.option("--reps", type=int, default=5000, show_default=True,
              help="Permutation replicates for the whole-distribution test.")
@click.option("--seed", type=int, default=0, show_default=True, help="Permutation RNG seed.")
@click.option("--output", default=None,
              help="Output folder (default: <config dir>/violin_<feature>_<statistic>/).")
@click.option("--figuresize", nargs=2, type=float, default=(5.0, 4.0), show_default=True,
              help="Figure size in inches (x y).")
def violin_cli(configfile, feature, statistic, classes, condition, group, bins, bin_range,
               test, unpaired, correction, filters, include_tomograms, exclude_tomograms,
               min_triangles, min_area, split_components, reps, seed, output, figuresize):
    """Violin plot of one FEATURE across membrane classes, one point per tomogram.

    CONFIGFILE: a pipeline config, or a multi-dataset config (a `datasets:` block).

    Each class gets a violin built from one value per tomogram: the area-weighted mean,
    median, histogram peak (mode), or standard deviation of the feature over that
    tomogram's surface for that class. `std` compares within-surface spread
    (heterogeneity) rather than central tendency.

    With --test, every pair of classes is tested and the plot is annotated with stars
    from the chosen test, applied to the p-value adjusted across all class pairs
    (--correction; Holm by default). The cutoffs come from the config's
    `statistics.star_cutoffs` (default * p<0.05, ** p<0.01, *** p<0.001,
    **** p<0.0001). Classes are measured in the same tomograms, so the tests are paired
    by tomogram unless --unpaired is given; each pair uses the tomograms that have both
    classes, and the ones left out are listed.

    With --split-components each organelle is a point and the tests treat organelles as
    independent. The intraclass correlation (ICC) per class says how strongly organelles
    cluster by tomogram; when it is high the stars overstate significance, and a warning
    says so.

    Writes report.txt, summary.csv, units.csv (one row per point), tests.csv (with
    --test) and the figure (<feature>_violin.svg/.png) into the output folder.
    """
    from .batch_compare import prepare_study
    from .dataset import explain_missing, explain_missing_anywhere
    from .multidataset import load_for_analysis
    from .surface_filters import parse_filters

    config = dict(load_config(configfile))
    multi = bool(config.get("datasets"))
    if not multi:
        from .config_utils import require_keys
        require_keys(config, ("seg_dir", "work_dir", "segmentation_values"), configfile)
        if condition is None:
            # Plain class comparison: tomogram metadata is not used, so a `groups:` block
            # that happens to be present (and possibly mislabeled) must not stop the plot.
            config.pop("groups", None)
    stats_cfg = dict(config.get("statistics") or {})
    if include_tomograms:
        stats_cfg["include_tomograms"] = (list(stats_cfg.get("include_tomograms") or [])
                                          + list(include_tomograms))
    if exclude_tomograms:
        stats_cfg["exclude_tomograms"] = (list(stats_cfg.get("exclude_tomograms") or [])
                                          + list(exclude_tomograms))
    config["statistics"] = stats_cfg

    try:
        ds = load_for_analysis(config, configfile)
    except ValueError as exc:
        raise click.ClickException(str(exc))
    clauses = parse_filters(list(stats_cfg.get("filters") or []) + list(filters))
    if classes:
        unknown = [c for c in classes if c not in ds.labels]
        if unknown:
            raise click.ClickException(f"--class {unknown} not among the classes {ds.labels}")
        used = list(dict.fromkeys(classes))
    else:
        used = [lab for lab in ds.labels if feature in ds.columns(lab)
                and not explain_missing(ds, feature, lab, clauses)]
    if not used:
        raise click.ClickException(explain_missing_anywhere(ds, feature, clauses))
    if test and len(used) < 2:
        click.echo(f"WARNING: --test needs at least 2 classes with '{feature}'; only found "
                   f"{used}. Plotting without tests.", err=True)
        test = None

    stat_name = {"mean": "area-weighted mean", "median": "area-weighted median",
                 "peak": "histogram peak (mode)",
                 "std": "area-weighted std (spread)"}[statistic]
    title = f"{feature} by class ({stat_name})"
    if clauses:
        from .surface_filters import describe
        title += f"\nfiltered: {describe(clauses)}"
    analysis = {"name": feature, "compare": "classes", "classes": used, "feature": feature,
                "statistic": statistic, "bins": bins, "title": title,
                "xlabel": f"{feature} ({statistic})", "figsize": list(figuresize)}
    if filters:
        analysis["filters"] = list(filters)
    if bin_range:
        analysis["range"] = list(bin_range)
    if condition is not None:
        analysis["condition"] = condition
    if min_triangles:
        analysis["min_triangles"] = min_triangles
    if min_area:
        analysis["min_area"] = min_area
    if unpaired or split_components:
        analysis["paired"] = False
    if test:
        analysis["stars"] = test
    else:
        analysis.update(tests="none", stars="none")
    study_cfg = {k: v for k, v in config.items()
                 if k not in ("comparison", "analyses", "regions", "variograms")}
    study_cfg["comparison"] = {"group": group, "correction": correction, "reps": reps,
                               "seed": seed}
    study_cfg["analyses"] = [analysis]
    out_dir = output or os.path.join(os.path.dirname(os.path.abspath(configfile)),
                                     f"violin_{feature}_{statistic}")
    try:
        study = prepare_study(study_cfg, configfile, output=out_dir, ds=ds, verbose=False,
                              require_group=condition is not None,
                              report_title="violin report")
    except ValueError as exc:
        raise click.ClickException(str(exc))
    if multi and condition is None:
        print(f"Pooling every tomogram of {len(ds.members)} datasets (pass --condition to "
              "use one group's tomograms).")
    study.run(split_components=split_components)


if __name__ == "__main__":
    violin_cli()
