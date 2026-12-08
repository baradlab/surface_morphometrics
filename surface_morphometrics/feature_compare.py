#! /usr/bin/env python
"""`morphometrics compare` -- compare one feature between the conditions of a group.

A quick, single-feature front end to the `compare_batch` engine. It builds a one-off
study in memory -- one analysis per membrane class that carries the feature (or the
classes / regions named with --class / --region) -- and runs it exactly as
`compare_batch` would, so the same data and settings give the same numbers in both.

For each class it reports, with the tomogram as the unit of replication:

  * per-tomogram summary tests (Mann-Whitney, Welch, KS on one value per tomogram);
  * a whole-distribution permutation test: an area-weighted KS (or Wasserstein)
    distance between the pooled condition distributions, with the condition label
    permuted across tomograms (or across organelles nested in tomograms, with
    --split-components), plus cluster confidence intervals per condition.

p-values are corrected across every class and pair of the run. The output folder holds
report.txt, summary.csv, tests.csv, units.csv and a violin per class.
"""

__author__ = "Benjamin Barad"
__email__ = "benjamin.barad@gmail.com"
__license__ = "GPLv3"

import os

import click

from .config_utils import load_config
from .multidataset import _available_groups, _group_buckets  # noqa: F401 (re-exported)

STATISTICS = ("median", "mean", "peak", "std")
# Before 2.0.0b7 `-s` chose the whole-distribution statistic; still accepted, with a note.
_OLD_STATISTICS = ("ks", "wasserstein")


def build_compare_study(config, ds, feature, group, classes=(), regions=(), filters=(),
                        statistic="median", bin_range=None, conditions=(), reference=None,
                        within=None, tests=(), distribution_statistic="ks",
                        correction="holm", reps=5000, seed=0, stars="none"):
    """The in-memory study `compare` runs: a copy of `config` with its own comparison
    and one analysis per class (or region). Raises ValueError when nothing carries the
    feature."""
    from .batch_compare import expand_regions
    from .dataset import explain_missing, explain_missing_anywhere
    from .surface_filters import parse_filters

    stats_cfg = config.get("statistics") or {}
    base = list(stats_cfg.get("filters", []) if isinstance(stats_cfg, dict) else [])
    extra = list(filters)
    analyses = []
    for region in regions:
        analyses.append({"name": str(region), "region": region})
    if classes:
        unknown = [c for c in classes if c not in ds.labels]
        if unknown:
            raise ValueError(f"--class {unknown} not among the classes {ds.labels}")
        analyses += [{"name": c, "class": c} for c in classes]
    if not analyses:
        clauses = parse_filters(base + extra)
        have = [lab for lab in ds.labels if feature in ds.columns(lab)
                and not explain_missing(ds, feature, lab, clauses)]
        if not have:
            raise ValueError(explain_missing_anywhere(ds, feature, clauses))
        analyses = [{"name": c, "class": c} for c in have]
    for a in analyses:
        a.update({"feature": feature, "statistic": statistic,
                  "title": f"{feature} on {a['name']}", "xlabel": feature})
        if extra:
            a["filters"] = list(extra)
        if bin_range:
            a["range"] = list(bin_range)
    analyses = expand_regions(analyses, config.get("regions"))
    for a in analyses:
        a["title"] = f"{feature} on {a['name']}"

    comparison = {"group": group, "correction": correction, "correction_family": "batch",
                  "reps": reps, "seed": seed, "stars": stars,
                  "distribution_statistic": distribution_statistic}
    if conditions:
        comparison["conditions"] = list(conditions)
    else:
        # Keep the config's names, colors and order when it has a comparison of this group.
        own = config.get("comparison") or {}
        if own.get("group", "condition") == group and own.get("conditions"):
            comparison["conditions"] = own["conditions"]
    if reference:
        comparison["reference"] = reference
    if within:
        comparison["within"] = within
    if tests:
        comparison["tests"] = list(tests)
    study_cfg = {k: v for k, v in config.items()
                 if k not in ("comparison", "analyses", "regions", "variograms")}
    study_cfg.update(comparison=comparison, analyses=analyses)
    return study_cfg


@click.command(name="compare")
@click.argument("configfile", type=click.Path(exists=True))
@click.option("-n", "--feature", required=True,
              help="Per-triangle column to compare (e.g. curvedness_VV, IMM_dist).")
@click.option("-g", "--group", "group", default="condition", show_default=True,
              help="Config group whose buckets are compared (`dataset` compares the "
                   "datasets of a multi-dataset config).")
@click.option("-c", "--class", "classes", multiple=True,
              help="Membrane class(es) to compare (repeatable; default: every class with "
                   "the feature).")
@click.option("-r", "--region", "regions", multiple=True,
              help="Named region(s) from the config's `regions:` block (repeatable).")
@click.option("--conditions", multiple=True,
              help="Buckets of GROUP to compare, in this order (repeatable, or one "
                   "comma-separated list: --conditions Tg,Vehicle; default: all).")
@click.option("--reference", default=None,
              help="Compare each condition against this one only (default: every pair).")
@click.option("--within", default=None,
              help="Compare conditions only inside each level of this other group "
                   "(e.g. morphology).")
@click.option("-s", "--statistic", type=click.Choice(STATISTICS + _OLD_STATISTICS),
              default="median", show_default=True,
              help="Per-tomogram summary for the violins and summary tests. (`ks` and "
                   "`wasserstein` are deprecated here: use --distribution-statistic.)")
@click.option("--range", "bin_range", type=(float, float), default=None,
              help="Histogram range for `--statistic peak` and the histogram figure.")
@click.option("--filter", "filters", multiple=True,
              help="Keep only triangles matching [CLASS:]PROPERTY OP VALUE (repeatable). "
                   "Merged with config statistics.filters.")
@click.option("--tests", "tests", multiple=True,
              help="Only these tests (repeatable): mann_whitney, welch, ks_summary, "
                   "permutation (default: all).")
@click.option("--distribution-statistic", type=click.Choice(_OLD_STATISTICS), default=None,
              help="What the whole-distribution permutation test measures [default: ks].")
@click.option("--stars", type=click.Choice(["none", "mwu", "ttest"]), default="none",
              show_default=True, help="Significance stars on the violins.")
@click.option("--split-components", is_flag=True, default=False,
              help="Use every connected component (organelle) as a unit; the condition is "
                   "still permuted per tomogram (nested), so the tomogram stays the unit "
                   "of replication.")
@click.option("--correction", type=click.Choice(["holm", "fdr_bh", "bonferroni", "none"]),
              default="holm", show_default=True,
              help="Multiple-comparison correction, across every class and pair tested.")
@click.option("--reps", type=int, default=5000, show_default=True,
              help="Permutation replicates for the p-value.")
@click.option("--seed", type=int, default=0, show_default=True, help="Permutation RNG seed.")
@click.option("--output", default=None,
              help="Output folder (default: <config dir>/compare_<feature>_<group>/).")
@click.option("--no-plots", is_flag=True, default=False, help="Skip the figures.")
def compare_cli(configfile, feature, group, classes, regions, conditions, reference, within,
                statistic, bin_range, filters, tests, distribution_statistic, stars,
                split_components, correction, reps, seed, output, no_plots):
    """Compare FEATURE between the conditions of GROUP, per membrane class.

    CONFIGFILE: a pipeline config with a `groups:` block, or a multi-dataset config (a
    `datasets:` block). Runs the `compare_batch` engine on a one-off study, so every
    number matches what `compare_batch` gives for the same analysis.
    """
    from .batch_compare import prepare_study
    from .multidataset import load_for_analysis

    if statistic in _OLD_STATISTICS:
        if distribution_statistic and distribution_statistic != statistic:
            raise click.ClickException(
                f"-s {statistic} conflicts with --distribution-statistic "
                f"{distribution_statistic}; pass only --distribution-statistic.")
        click.echo(f"NOTE: `-s {statistic}` is deprecated: `--statistic` now chooses the "
                   "per-tomogram summary (median by default). Use --distribution-statistic "
                   f"{statistic} for the whole-distribution test.", err=True)
        distribution_statistic, statistic = statistic, "median"

    conditions = [c.strip() for value in conditions for c in value.split(",") if c.strip()]
    config = load_config(configfile)
    if not config.get("datasets"):
        from .config_utils import require_keys
        require_keys(config, ("seg_dir", "work_dir", "segmentation_values"), configfile)
    try:
        ds = load_for_analysis(config, configfile)
        study_cfg = build_compare_study(
            config, ds, feature, group, classes=classes, regions=regions, filters=filters,
            statistic=statistic, bin_range=bin_range, conditions=conditions,
            reference=reference, within=within, tests=tests,
            distribution_statistic=distribution_statistic or "ks",
            correction=correction, reps=reps, seed=seed, stars=stars)
        out_dir = output or os.path.join(os.path.dirname(os.path.abspath(configfile)),
                                         f"compare_{feature}_{group}")
        study = prepare_study(study_cfg, configfile, output=out_dir, ds=ds, verbose=False)
    except ValueError as exc:
        msg = str(exc).replace("Set `comparison.group` to the one to compare (it defaults "
                               "to `condition`).", "Pass it with -g.")
        raise click.ClickException(msg)
    study.run(split_components=split_components, plots=not no_plots)


if __name__ == "__main__":
    compare_cli()
