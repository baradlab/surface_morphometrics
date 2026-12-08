#! /usr/bin/env python
"""`morphometrics features` and `morphometrics new_study`: the first two steps of a study.

`features` answers "what can I compare?" from the user's own data: the membrane classes,
which group bucket each tomogram lands in, and the per-triangle columns each class has,
each with a one-line meaning and how many surfaces carry it.

`new_study` writes a starter `groups:` / `comparison:` / `analyses:` block into the config,
built from the same information: groups suggested from shared tomogram-name prefixes, one
runnable analysis, and every other available analysis listed but commented out. The user
edits a draft whose names are guaranteed to exist, instead of writing YAML from nothing.
"""

__author__ = "Benjamin Barad"
__email__ = "benjamin.barad@gmail.com"
__license__ = "GPLv3"

import os
import re
from glob import glob

import numpy as np

import click

from .config_utils import load_config

# One-line meanings for the per-triangle columns (full entries: docs/quantifications.md).
# Lengths are in nm unless the surfaces were generated with `angstroms: true`.
COLUMN_MEANINGS = {
    "area": "triangle area (weights every statistic)",
    "curvedness_vv": "curvature magnitude (1/nm); the preferred curvature measure",
    "mean_curvature_vv": "mean curvature, signed (1/nm)",
    "gauss_curvature_vv": "Gaussian curvature, signed (1/nm^2)",
    "shape_index_vv": "local shape, -1 (cup) to +1 (cap)",
    "shape_index_cat": "local shape in nine categories (from shape_index_VV)",
    "kappa_1": "larger principal curvature (1/nm)",
    "kappa_2": "smaller principal curvature (1/nm)",
    "min_curvature": "minimum curvature, earlier estimate (prefer the _VV columns)",
    "max_curvature": "maximum curvature, earlier estimate (prefer the _VV columns)",
    "mean_curvature": "mean curvature, earlier estimate (prefer mean_curvature_VV)",
    "gauss_curvature": "Gaussian curvature, earlier estimate (prefer gauss_curvature_VV)",
    "orientation_class": "surface vs crease classification from pycurv",
    "verticality": "angle of the surface to the tomogram XY plane (degrees, 0-90)",
    "self_dist_min": "nearest distance to the same membrane along the normal (nm)",
    "self_dist_far": "far-side distance to the same membrane along the normal (nm)",
    "average_width": "width of the whole connected region (one value per region)",
    "thickness": "local membrane thickness from the density profile (nm)",
    "offset": "distance from the mesh to the fitted bilayer center (nm)",
    "bilayer_resolution": "how clearly the two leaflets were resolved (0-1)",
    "forced_bilayer_prior": "1 where thickness relied on a forced bilayer prior",
    "component_number": "connected-component (organelle) label",
}

# Columns that are bookkeeping (ids, vectors, coordinates), not things to compare.
_HIDDEN = re.compile(r"(^index$|_x$|_y$|_z$|_neighbor_index$|^self_id_)", re.I)


def column_meaning(column, labels=()):
    """A one-line meaning for a column, including the per-class `<CLASS>_dist` family."""
    if column.lower() in COLUMN_MEANINGS:
        return COLUMN_MEANINGS[column.lower()]
    for label in labels:
        if column == f"{label}_dist":
            return f"distance to the nearest {label} (nm)"
        if column == f"{label}_orientation":
            return f"angle to the nearest {label} triangle (degrees, 0-90)"
    if column.endswith("_dist"):
        return f"distance to the nearest {column[:-5]} (nm)"
    if "patch" in column:
        return "patch label or distance (see the patch tools in the README)"
    return ""


def comparable_columns(columns):
    """Columns worth offering as features: drop ids, coordinates, vectors and `area`."""
    return [c for c in columns if not _HIDDEN.search(c) and c.lower() != "area"]


def _load(config, configfile):
    """(dataset, group_problem): the study's data, still loaded if `groups:` is invalid."""
    from .multidataset import load_for_analysis
    try:
        return load_for_analysis(config, configfile), None
    except ValueError as exc:
        if config.get("datasets"):
            raise click.ClickException(str(exc))
        from .dataset import Dataset
        bare = dict(config, groups={})
        return Dataset.from_config(bare), str(exc)


def _group_table(ds):
    """{group: {bucket: [tomograms]}} from the loaded metadata."""
    table = {}
    for stratum in ds.tomograms():
        for group, bucket in ds.metadata(stratum).items():
            table.setdefault(group, {}).setdefault(bucket, []).append(stratum)
    return table


def _short(names, n=3):
    return ", ".join(names[:n]) + (f", ... ({len(names)})" if len(names) > n else "")


@click.command(name="features")
@click.argument("configfile", type=click.Path(exists=True))
@click.option("--all-columns", is_flag=True, default=False,
              help="Also list bookkeeping columns (ids, coordinates, vectors).")
def features_cli(configfile, all_columns):
    """List what can be compared: classes, group assignments, and each class's columns.

    CONFIGFILE: a pipeline config (seg_dir/work_dir) or a multi-dataset config.
    """
    config = load_config(configfile)
    if not config.get("datasets"):
        from .config_utils import require_keys
        require_keys(config, ("seg_dir", "work_dir", "segmentation_values"), configfile)
    ds, group_problem = _load(config, configfile)
    if not any(True for lab in ds.labels for _ in _present(ds, lab)):
        raise click.ClickException(diagnose_no_surfaces(config))

    print(f"Tomograms: {len(ds)}")
    print("Classes:   " + ", ".join(
        f"{lab} ({sum(1 for _ in _present(ds, lab))} surfaces)" for lab in ds.labels))

    print("\nGroups:")
    if group_problem:
        print("  PROBLEM: " + group_problem.replace("\n", "\n  "))
    table = _group_table(ds)
    if not table:
        print("  none defined. Add a `groups:` block (or run `morphometrics new_study`)\n"
              "  to compare conditions; comparing classes needs at least one bucket.")
    for group, buckets in table.items():
        print(f"  {group}:")
        for bucket, names in buckets.items():
            print(f"    {bucket:<20s} {len(names):3d}  {_short(names)}")

    print("\nColumns (number of surfaces with each):")
    for lab in ds.labels:
        cols = ds.columns(lab)
        n_surf = sum(1 for _ in _present(ds, lab))
        shown = list(cols) if all_columns else comparable_columns(cols)
        print(f"  {lab}:")
        if not shown:
            print("    (no surface files found)")
        for col in shown:
            meaning = column_meaning(col, ds.labels)
            print(f"    {col:<22s} {cols[col]:3d}/{n_surf:<3d} {meaning}")
    if config.get("regions"):
        _print_regions(ds, config["regions"])
    print("\nUse these names as `class:` and `feature:` in an analysis; "
          "lengths are nm unless surfaces were made with `angstroms: true`.")


def region_coverage(ds, region):
    """(mean share of the class's area the region holds, surfaces with any of it, surfaces).

    The share is averaged over the class's surfaces; a region that selects nothing shows
    0% here, before any analysis runs on it.
    """
    from .surface_filters import filter_mask, parse_filters

    clauses = parse_filters(region.get("filters"))
    label = region["class"]
    shares, hit, total = [], 0, 0
    members = list(ds.members.values()) if hasattr(ds, "members") else [ds]
    for member in members:
        if label not in member.labels:
            continue
        for tomo in member.tomograms():
            if not member.exists(tomo, label):
                continue
            df = member.load(tomo, label)
            area = (df["area"].to_numpy(dtype=float) if "area" in df
                    else np.ones(len(df)))
            mask = filter_mask(df, clauses, label)
            total += 1
            if area.sum() > 0:
                shares.append(float(area[mask].sum() / area.sum()))
            hit += bool(mask.any())
    return (float(np.mean(shares)) if shares else 0.0), hit, total


def _print_regions(ds, regions):
    from .batch_compare import check_regions
    print("\nRegions (share of the class's area, averaged over surfaces):")
    problems = check_regions(regions)
    if problems:
        print("  PROBLEM: " + "\n  PROBLEM: ".join(problems))
        return
    from .dataset import explain_missing
    from .surface_filters import parse_filters
    for name, r in regions.items():
        filters = ", ".join(r.get("filters") or []) or "(whole class)"
        missing = explain_missing(ds, None, r["class"], parse_filters(r.get("filters")))
        if missing:
            print(f"  {name:<16s} {r['class']:<6s} PROBLEM: {' '.join(missing)}")
            continue
        share, hit, total = region_coverage(ds, r)
        note = "" if hit == total else f"  (empty on {total - hit} of {total} surfaces)"
        print(f"  {name:<16s} {r['class']:<6s} {100 * share:5.1f}%  {filters}{note}")


def diagnose_no_surfaces(config):
    """Why no quantified surface was found, as a message naming the likely fixes."""
    if config.get("datasets"):
        return ("no quantified surfaces were found in any dataset. Check each dataset's "
                "`work_dir` (relative paths are read from the config's folder) and "
                "`segmentation_values`, and that the pipeline has run pycurv there.")
    seg_dir, work_dir = config.get("seg_dir", ""), config.get("work_dir", "")
    rh = (config.get("curvature_measurements") or {}).get("radius_hit", 9)
    if not os.path.isdir(seg_dir):
        return (f"seg_dir {seg_dir!r} does not exist (relative paths are read from the "
                f"folder you run the command in: {os.getcwd()}).")
    segs = sorted(glob(os.path.join(seg_dir, "*.mrc")))
    if not segs:
        return f"no .mrc segmentations in seg_dir {seg_dir!r}."
    if not os.path.isdir(work_dir):
        return (f"work_dir {work_dir!r} does not exist; run the pipeline first "
                "(make_meshes, then pycurv).")
    csvs = glob(os.path.join(work_dir, "*.AVV_rh*.csv"))
    if not csvs:
        return (f"no curvature results (*.AVV_rh{rh}.csv) in work_dir {work_dir!r}; run "
                "`morphometrics pycurv` first (`morphometrics status` shows what has run).")
    other = sorted({c.split(".AVV_rh")[1].split(".")[0].split("_")[0] for c in csvs})
    if str(rh) not in other:
        return (f"work_dir has curvature results for radius_hit {', '.join(other)}, but "
                f"curvature_measurements.radius_hit is {rh}. Set it to the value you ran "
                "pycurv with.")
    labels = list((config.get("segmentation_values") or {}).keys())
    return (f"work_dir has *.AVV_rh{rh}.csv files, but none is named "
            f"<segmentation>_<label>.AVV_rh{rh}.csv for a segmentation in seg_dir "
            f"({os.path.basename(segs[0])}, ...) and a label in segmentation_values "
            f"({', '.join(labels)}). Check that seg_dir and segmentation_values are the ones "
            "the pipeline ran with.")


def _present(ds, label):
    """Yield one entry per present surface of `label` (works for multi-datasets too)."""
    members = list(ds.members.values()) if hasattr(ds, "members") else [ds]
    for member in members:
        if label in member.labels:
            for tomo in member.tomograms():
                if member.exists(tomo, label):
                    yield tomo


# ---------------------------------------------------------------------------
# new_study
# ---------------------------------------------------------------------------

def suggest_groups(tomograms):
    """Buckets from shared name prefixes, or None if the names show no clear grouping.

    `ctrl_ts_001`, `ctrl_ts_002`, `drug_ts_001` -> {ctrl: ["ctrl_*"], drug: ["drug_*"]}.
    A grouping is offered only with 2 to 6 prefixes, each shared by at least 2 tomograms,
    and only if it assigns every tomogram to exactly one bucket.
    """
    from .dataset import assign_groups

    split = [re.match(r"([A-Za-z0-9]+)([_\-.])", t) for t in tomograms]
    if not tomograms or not all(split):
        return None
    counts = {}
    for m in split:
        counts.setdefault((m.group(1), m.group(2)), 0)
        counts[(m.group(1), m.group(2))] += 1
    if not 2 <= len(counts) <= 6 or min(counts.values()) < 2:
        return None
    buckets = {prefix: [f"{prefix}{sep}*"] for prefix, sep in counts}
    try:
        assign_groups(tomograms, {"condition": buckets})
    except ValueError:
        return None
    return buckets


def _slug(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def draft_study(ds, existing_groups=None):
    """The YAML text of a starter study block for `ds` (see the module docstring)."""
    labels = list(ds.labels)
    columns = {lab: comparable_columns(ds.columns(lab)) for lab in labels}
    lines = ["", "# ---------------------------------------------------------------------",
             "# Statistics study -- drafted by `morphometrics new_study`. Edit freely, then:",
             "#   morphometrics compare_batch <this config>",
             "# See docs/getting_started.md for what each setting does.",
             "# ---------------------------------------------------------------------"]

    group_names = []
    if existing_groups:
        group = "condition" if "condition" in existing_groups else next(iter(existing_groups))
        group_names = list(existing_groups[group])
        lines += [f"# (using your existing `groups:` block; comparing its `{group}` group)"]
    else:
        group = "condition"
        buckets = suggest_groups([str(t) for t in ds.tomograms()])
        if buckets:
            group_names = list(buckets)
            lines += ["# Groups were guessed from the tomogram names; rename the buckets and",
                      "# check that `morphometrics features` assigns every tomogram correctly.",
                      "groups:", "  condition:"]
            lines += [f'    {name}: ["{pats[0]}"]' for name, pats in buckets.items()]
        else:
            group_names = ["All"]
            lines += ["# The tomogram names show no clear grouping, so every tomogram is in one",
                      "# bucket. To compare conditions, list each one's names or globs, e.g.",
                      '#     Control: ["ctrl_*"]', '#     Treated: ["drug_*"]',
                      "groups:", "  condition:", '    All: "*"']

    lines += ["", "comparison:", f"  group: {group}",
              "  correction: holm        # multiple-comparison correction (or fdr_bh, none)",
              "  # reference: <bucket>   # test each condition against this one only",
              "  # stars: mwu            # significance stars on the violins"]
    others = [g for g in (existing_groups or {}) if g != group]
    if others:
        lines += [f"  # {'within: ' + others[0]:<22s}# compare {group}s only inside each "
                  f"{others[0]} level"]
    else:
        lines += ["  # within: <group>       # compare only inside each level of another "
                  "group (e.g. morphology)"]
    lines += ["  # tests: [mann_whitney, welch, ks_summary, wilcoxon, paired_t, permutation]",
              "  #                       # run only some tests (default: all of these)"]

    first_class = next((lab for lab in labels if "curvedness_VV" in columns[lab]),
                       next((lab for lab in labels if columns[lab]), None))
    first_feature = ("curvedness_VV" if first_class and "curvedness_VV" in columns[first_class]
                     else (columns[first_class][0] if first_class else None))
    lines += ["", "analyses:"]
    two_conditions = len(group_names) >= 2
    if first_class and two_conditions:
        lines += [f"  - name: {_slug(first_class + '_' + first_feature)}",
                  f"    class: {first_class}",
                  f"    feature: {first_feature}    # {column_meaning(first_feature, labels)}"]
    multi_class = [lab for lab in labels
                   if first_feature and first_feature in columns[lab]]
    # Two subset comparisons, in the same structure as condition comparisons: classes
    # against each other, and one class split by a distance filter into subcompartments.
    class_block = ([f"  - name: classes_{_slug(first_feature)}",
                    f"    feature: {first_feature}",
                    "    subsets:                  # compare classes, paired by tomogram",
                    *[f"      {lab}: {{class: {lab}}}" for lab in multi_class]]
                   if first_feature and len(multi_class) >= 2 else [])
    split = next(((lab, col) for lab in labels for col in columns[lab]
                  if col.endswith("_dist") and not col.startswith("self")
                  and first_feature in columns[lab]), None)
    filter_block = []
    if split:
        lab, col = split
        target = col[:-len("_dist")]
        near, far = f"{lab}_near_{target}", f"{lab}_far_from_{target}"
        # Regions are top-level, so they go before `analyses:` (commented, like their use).
        at = lines.index("analyses:")
        lines[at:at] = [
            "# Named regions: a part of one membrane, defined once and used by name in any",
            "# analysis (`region: <name>`, or `subsets: [<name>, <name>]`). Uncomment to use.",
            "# regions:",
            f'#   {near}: {{class: {lab}, filters: ["{lab}:{col}<20"]}}',
            f'#   {far}: {{class: {lab}, filters: ["{lab}:{col}>40"]}}', ""]
        filter_block = [f"  - name: {_slug(lab + '_' + first_feature)}_by_{_slug(col)}",
                        f"    feature: {first_feature}",
                        f"    subsets: [{near}, {far}]   # the regions above, paired"]
    if class_block and not two_conditions:
        lines += class_block
        class_block = []
    for block in (class_block, filter_block):
        lines += ["  # " + line.strip() if i == 0 else "  #   " + line[4:]
                  for i, line in enumerate(block)]
    region_lines = []
    if split:
        lab, col = split
        far = f"{lab}_far_from_{col[:-len('_dist')]}"
        region_lines = ["", f"  # Restricted to a region (uncomment `regions:` above; use "
                            f"{lab}_near_{col[:-len('_dist')]} for the other):"]
        region_lines += [f"  # - {{name: {_slug(far + '_' + c)}, region: {far}, feature: {c}}}"
                         for c in columns[lab] if c != col]
    lines += ["", "  # More analyses your data supports -- uncomment the ones you want.",
              "  # Add `filters: [\"IMM:OMM_dist>40\"]` (or `region: <name>`) to restrict one",
              "  # to part of a membrane."]
    for lab in labels:
        for col in columns[lab]:
            if lab == first_class and col == first_feature:
                continue
            meaning = column_meaning(col, labels)
            lines.append(f"  # - {{name: {_slug(lab + '_' + col)}, class: {lab}, "
                         f"feature: {col}}}" + (f"    # {meaning}" if meaning else ""))
    lines += region_lines
    return "\n".join(lines) + "\n"


@click.command(name="new_study")
@click.argument("configfile", type=click.Path(exists=True))
@click.option("--print", "print_only", is_flag=True, default=False,
              help="Print the draft instead of appending it to CONFIGFILE.")
def new_study_cli(configfile, print_only):
    """Append a starter statistics study (groups, comparison, analyses) to CONFIGFILE.

    The draft is built from your data: groups guessed from tomogram names, one analysis
    ready to run, and every other available analysis listed but commented out.
    """
    import yaml

    from .batch_compare import check_settings, validate_analyses

    config = load_config(configfile)
    if config.get("datasets"):
        raise click.ClickException(
            "new_study works on a single-run pipeline config (seg_dir/work_dir). For a "
            "multi-dataset study, start from the example in docs/dataset.md "
            "(\"Multi-dataset comparisons\").")
    from .config_utils import require_keys
    require_keys(config, ("seg_dir", "work_dir", "segmentation_values"), configfile)
    present = [k for k in ("comparison", "analyses") if config.get(k)]
    if present and not print_only:
        raise click.ClickException(
            f"{configfile} already has {' and '.join(f'`{k}:`' for k in present)}; edit it "
            "directly, or run with --print to see a fresh draft without changing the file.")
    ds, group_problem = _load(config, configfile)
    if not any(True for lab in ds.labels for _ in _present(ds, lab)):
        raise click.ClickException(diagnose_no_surfaces(config))
    if group_problem:
        raise click.ClickException(
            "the config's `groups:` block does not assign every tomogram; fix it first "
            f"(see `morphometrics features`):\n{group_problem}")
    text = draft_study(ds, existing_groups=config.get("groups") or None)

    # The draft must load and validate as written.
    merged = dict(config)
    merged.update(yaml.safe_load(text) or {})
    problems = check_settings(merged.get("comparison"), merged.get("analyses"))
    if problems:
        raise click.ClickException("internal error drafting the study:\n" + "\n".join(problems))
    validate_analyses(merged.get("analyses") or [])

    if print_only:
        click.echo(text)
        return
    with open(configfile, "a") as handle:
        handle.write(text)
    n = len(merged.get("analyses") or [])
    click.echo(f"Appended a starter study to {configfile}: groups, comparison, and {n} "
               "analysis ready to run (more listed as comments). Edit it, then run:\n"
               f"  morphometrics compare_batch {os.path.basename(configfile)}")


if __name__ == "__main__":
    features_cli()
