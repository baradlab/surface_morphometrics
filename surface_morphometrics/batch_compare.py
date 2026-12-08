#! /usr/bin/env python
"""`morphometrics compare_batch` -- an N-way comparison of many analyses, from config.

`compare` and `violin` answer one question (one feature); they are front ends that build
a one-off study and run it through this engine. A study usually asks a dozen: the same set of conditions compared on distances, curvature of several
subcompartments, verticality, spread... `compare_batch` reads the whole specification
from the config and runs every analysis at both levels of comparison:

  * **per-unit summary level** -- one area-weighted summary per tomogram (or organelle):
    a violin per condition, and pairwise Mann-Whitney / Welch / summary-KS tests
    (`morphometrics_stats.pairwise_tests`);
  * **pooled-distribution level** -- an area-weighted KS effect size between the pooled
    condition distributions, with a permutation p-value that treats the tomogram as the
    unit (`spatial_stats.permutation_test`, flat or nested with --split-components), and
    per-condition `cluster_t_interval` confidence intervals. Every p-value is reported
    next to its permutation floor.

Works on a single run (`seg_dir`/`work_dir` + `groups:`) or on several runs federated by a
`datasets:` block (see `multidataset`). Config schema::

    comparison:
      group: condition              # the groups: block whose buckets are compared
      conditions:                   # report/plot order; strings or dicts
        - {name: Control, short: Ctrl, color: "#D55E00"}
        - Mutant
      reference: Control            # optional: test each condition vs this one only
                                    # (both levels; all_summary_pairs: true keeps every
                                    # pair at the summary level, as before 2.0.0b7)
      pairs: [[A, B], [C, D]]       # optional: exactly these pairs (overrides reference)
      within: morphology            # optional: compare only inside each level of this
                                    # group; one correction family across levels
      tests: [mann_whitney, permutation]  # optional: only these tests (default: all of
                                    # mann_whitney welch ks_summary wilcoxon paired_t
                                    # permutation; inapplicable ones are ignored)
      separator_after: 1            # optional: dashed line after this violin
      correction: holm              # optional: holm (default) | fdr_bh | bonferroni | none
      correction_family: analysis   # optional: analysis (default) | batch
      stars: none                   # optional: mwu | ttest | none (default): significance
                                    # stars on the violins, from the corrected per-tomogram
                                    # test (Wilcoxon / paired t for class analyses);
                                    # cutoffs from statistics.star_cutoffs (below)
      exact: true                   # optional: false = always sample permutations
                                    # (reproduces results from before 2.0.0b7)
      distribution_statistic: ks    # optional: ks (default) | wasserstein -- what the
                                    # pooled-distribution permutation test measures
    statistics:
      min_triangles: 0              # optional: drop smaller units in every analysis
      min_area: 0                   #   (an analysis's own setting wins)
      star_cutoffs: standard        # optional: standard (default: * <0.05, ** <0.01,
                                    # *** <0.001, **** <0.0001) | legacy (the pre-2.0.0b7
                                    # *** <0.005, **** <0.001) | a list, e.g. [0.05, 0.01]
    regions:                        # optional: parts of a membrane, used by name
      Crista: {class: IMM, filters: ["IMM:OMM_dist>40"]}

    analyses:
      - name: imm_omm_distance      # output file stem
        class: OMM
        feature: IMM_dist
        statistic: median           # per-unit summary: median (default) | mean | peak | std
        range: [5, 25]              # histogram x range (and peak binning)
        ylim: [10, 20]              # optional: violin y-axis limits
        filters: ["OMM:IMM_dist<40"]
        ci_statistic: median        # optional: summary for the CIs (mean | median)
        distribution_test: true     # optional: false skips the pooled test
                                    # (default false for statistic: std)
        title: OMM-IMM distance     # optional plot title / axis label
        xlabel: Distance (nm)
        bins: 100                   # optional: histogram bins for statistic: peak
        figsize: [5, 4]             # optional: violin size in inches
        # tests: none               # plots and units.csv only, no tests
        # distribution_statistic: wasserstein   # as in comparison:, for this analysis
        # region: Crista            # instead of class + filters (filters then add to it)
        # reference / pairs / within / tests: as in comparison:, for this analysis only

Analyses can instead compare MEMBRANE CLASSES within one condition (e.g. OMM vs IMM vs
ER in the vehicle cells). Every tomogram carries all the classes, so this is a paired
design and uses paired tests: a Wilcoxon signed-rank / paired t-test on the per-tomogram
summaries, and a permutation test that swaps the class labels within each tomogram
(`spatial_stats.paired_permutation_test`)::

      - name: omm_vs_imm_curvedness
        compare: classes            # default `conditions`
        classes: [OMM, IMM, ER]     # at least two; classes lacking the feature are dropped
        condition: Vehicle          # optional: one bucket of comparison.group (omit = all)
        feature: curvedness_VV
        statistic: peak
        range: [0, 0.1]
        reference: OMM              # optional: test each class vs this one only
        pairs: [[OMM, IMM]]         # optional: exactly these class pairs
        colors: {OMM: "#D55E00"}    # optional: class -> color (others use the palette)
        center: median              # optional: per-tomogram shift before pooling
                                    # (median | mean | null; see paired_permutation_test)
        paired: false               # optional: independent tests (Mann-Whitney / Welch /
                                    # summary KS, permutation across units) instead

A tomogram missing one class of a pair is left out of that pair's paired tests; the log,
tests.csv (`n_only_a` / `n_only_b`) and report name it.

Variograms (spatial-correlation QC, `feature_variogram`) can run with the study::

    variograms:
      - name: thickness_qc          # folder under <output>/variograms/
        feature: thickness
        classes: [OMM, IMM]         # or region: Crista; default every class
        max_h: 60                   # and bins, seeds, min_pairs, min_triangles,
                                    # geodesic, classical, model, seed, filters

Writes into the output directory: `report.txt`; `summary.csv` (one row per analysis x
condition, or x class); `tests.csv` (one row per test, with a `level` column; absent when
nothing was tested); `units.csv` (one row per tomogram or organelle per subset: the dots on
the violins); per-analysis violin and histogram SVG/PNGs; and `variograms/<name>/`.
"""

__author__ = "Benjamin Barad"
__email__ = "benjamin.barad@gmail.com"
__license__ = "GPLv3"

import os
from collections import Counter
from itertools import combinations

import click
import numpy as np
import pandas as pd

from .config_utils import load_config

# Okabe-Ito, colorblind-safe; used for conditions without an explicit color.
_PALETTE = ["#D55E00", "#0072B2", "#009E73", "#CC79A7", "#E69F00", "#56B4E9",
            "#F0E442", "#000000"]


def parse_conditions(comparison, buckets):
    """Normalize `comparison.conditions` to a list of {name, short, color} dicts.

    Entries may be bare names or dicts; when the list is absent every declared bucket of
    the group is used, in config order.
    """
    raw = comparison.get("conditions") or list(buckets)
    out = []
    for i, entry in enumerate(raw):
        if not isinstance(entry, dict):
            entry = {"name": entry}
        if "name" not in entry:
            raise ValueError(f"comparison.conditions entry {entry!r} has no `name`")
        name = str(entry["name"])
        out.append({"name": name, "short": str(entry.get("short", name)),
                    "color": entry.get("color", _PALETTE[i % len(_PALETTE)])})
    return out


def _pairs(comparison, present, reference):
    """The condition pairs to test: configured `pairs`, else vs `reference`, else all."""
    if comparison.get("pairs"):
        return [(a, b) for a, b in comparison["pairs"] if a in present and b in present]
    if reference in present:
        return [(reference, n) for n in present if n != reference]
    return list(combinations(present, 2))


COMPARISON_KEYS = ("group", "conditions", "reference", "pairs", "separator_after",
                   "correction", "correction_family", "reps", "seed", "output", "exact",
                   "stars", "all_summary_pairs", "tests", "within",
                   "distribution_statistic")
STATISTICS_KEYS = ("filters", "include_tomograms", "exclude_tomograms", "min_triangles",
                   "min_area", "cache", "star_cutoffs")
_COMMON_ANALYSIS_KEYS = ("name", "compare", "feature", "statistic", "range", "filters",
                         "ci_statistic", "distribution_test", "title", "xlabel",
                         "min_triangles", "min_area", "stars", "ylim", "tests",
                         "distribution_statistic", "bins", "figsize")
CONDITION_ANALYSIS_KEYS = _COMMON_ANALYSIS_KEYS + ("class", "region", "reference", "pairs",
                                                   "within", "paired")
SUBSETS_ANALYSIS_KEYS = _COMMON_ANALYSIS_KEYS + ("subsets", "class", "region", "condition",
                                                 "reference", "pairs", "center", "colors",
                                                 "within", "paired")
REGION_KEYS = ("class", "filters")
CLASS_ANALYSIS_KEYS = _COMMON_ANALYSIS_KEYS + ("classes", "condition", "reference", "pairs",
                                               "center", "colors", "paired")
DISTRIBUTION_STATISTICS = ("ks", "wasserstein")
_DIST_LABEL = {"ks": "KS", "wasserstein": "Wasserstein"}


STARS = ("mwu", "ttest", "none", "mann_whitney", "welch", "wilcoxon", "paired_t")

# The statistical tests an analysis can run (`tests:`), the comparisons each applies to,
# and the tests.csv column prefix each one writes on the per-tomogram summary rows.
TESTS = ("mann_whitney", "welch", "ks_summary", "wilcoxon", "paired_t", "permutation")
TEST_ALIASES = {"mwu": ("mann_whitney",), "ttest": ("welch", "paired_t"),
                "ks": ("ks_summary",), "t_test": ("welch", "paired_t")}
_APPLICABLE = {"conditions": ("mann_whitney", "welch", "ks_summary", "permutation"),
               "paired": ("wilcoxon", "paired_t", "permutation")}
_TEST_COLUMNS = {"mann_whitney": "mwu_", "welch": "ttest_", "ks_summary": "ks_",
                 "wilcoxon": "wilcoxon_", "paired_t": "ttest_rel_"}
# A `stars` choice -> the test it draws, for condition / paired analyses.
_STAR_TEST = {"mwu": ("mann_whitney", "wilcoxon"), "ttest": ("welch", "paired_t"),
              "mann_whitney": ("mann_whitney", "wilcoxon"), "wilcoxon": ("mann_whitney",
                                                                         "wilcoxon"),
              "welch": ("welch", "paired_t"), "paired_t": ("welch", "paired_t")}


def is_paired(analysis, plan=None):
    """True when this analysis gets the paired tests: subsets measured in the same
    tomograms (classes, or one class split by filters), unless it says `paired: false`."""
    plan = plan or resolve_subsets(analysis)
    return plan.kind == "paired" and analysis.get("paired", True) is not False


def distribution_statistic(analysis, comparison=None):
    """What the whole-distribution permutation test measures: `ks` (default) or
    `wasserstein` (in the feature's own units). Per analysis, else comparison."""
    return analysis.get("distribution_statistic",
                        (comparison or {}).get("distribution_statistic", "ks"))


def selected_tests(analysis, comparison=None):
    """The tests this analysis runs: its `tests`, else comparison.tests, else all.

    Names may be long (`mann_whitney`) or the short column names (`mwu`, `ttest`, `ks`).
    Tests that do not apply to this kind of comparison are ignored (e.g. `wilcoxon` in a
    condition analysis). Raises ValueError for an unknown name or when nothing applies.
    `distribution_test: false` (or a `std` summary) leaves out `permutation`.
    `tests: none` runs no tests at all (plots and summaries only) and returns [].
    """
    from .config_utils import did_you_mean
    name = analysis.get("name", "?")
    raw = analysis.get("tests", (comparison or {}).get("tests"))
    if raw in ("none", []) or raw is False:
        return []
    kind = "paired" if is_paired(analysis) else "conditions"
    if raw is None:
        chosen = list(TESTS)
    else:
        if isinstance(raw, str):
            raw = [raw]
        if not isinstance(raw, (list, tuple)):
            raise ValueError(f"analysis {name!r}: `tests` must be a list, e.g. "
                             "[mann_whitney, permutation]")
        chosen = []
        for t in raw:
            if t in TESTS:
                chosen.append(t)
            elif t in TEST_ALIASES:
                chosen += TEST_ALIASES[t]
            else:
                raise ValueError(f"analysis {name!r}: unknown test `{t}`."
                                 f"{did_you_mean(str(t), list(TESTS) + list(TEST_ALIASES))}"
                                 f" Tests: {', '.join(TESTS)}.")
    applicable = [t for t in _APPLICABLE[kind] if t in chosen]
    stat = analysis.get("statistic", DEFAULT_STATISTIC)
    if not analysis.get("distribution_test", stat != "std") and "permutation" in applicable:
        applicable.remove("permutation")
    if not applicable:
        what = ("a paired (class / region) comparison" if kind == "paired"
                else "a condition comparison")
        raise ValueError(f"analysis {name!r}: none of its tests apply to {what}; choose "
                         f"from {', '.join(_APPLICABLE[kind])}.")
    return applicable


def _drop_unselected(rows, tests, kind):
    """Remove the columns of summary-level tests that were not selected (in place).

    Each test's p-values are corrected on their own, so removing one never changes
    another's adjusted p.
    """
    drop = [t for t in _APPLICABLE[kind] if t != "permutation" and t not in tests]
    for r in rows:
        for key in list(r):
            for t in drop:
                prefix = _TEST_COLUMNS[t]
                if key.startswith(prefix) and not (t == "welch"
                                                   and key.startswith("ttest_rel_")):
                    del r[key]
                    break
    return rows
# Per-tomogram summary when an analysis gives none. `median` needs no histogram range and
# is robust to long tails; `peak` (the histogram mode) stays available.
DEFAULT_STATISTIC = "median"

def star_column(analysis, comparison):
    """The tests.csv star column to draw on this analysis's violin, or None for no stars.

    `stars` (per analysis, else comparison.stars, default none): `mwu` draws Mann-Whitney
    stars for condition analyses and Wilcoxon signed-rank stars for paired class
    analyses; `ttest` draws Welch / paired t-test stars. Stars always come from the
    per-tomogram summary test (what the violin shows) and its corrected p-value.
    """
    choice = analysis.get("stars", comparison.get("stars", "none"))
    if choice in (None, "none", False):
        return None
    test = _STAR_TEST[choice][1 if is_paired(analysis) else 0]
    return _TEST_COLUMNS[test] + "stars"


def check_stars_against_tests(analysis, comparison):
    """Error message if this analysis's stars would come from a test it does not run."""
    choice = analysis.get("stars", comparison.get("stars", "none"))
    if choice in (None, "none", False):
        return None
    test = _STAR_TEST[choice][1 if is_paired(analysis) else 0]
    tests = selected_tests(analysis, comparison)
    if test not in tests:
        return (f"analysis {analysis['name']!r}: stars `{choice}` come from the {test} test, "
                f"which this analysis does not run (tests: {', '.join(tests) or 'none'}). "
                "Add it to `tests`, or choose other stars.")
    return None


def _draw_violins(jobs):
    """Draw the deferred violins, annotated from their (now corrected) test rows."""
    import matplotlib.pyplot as plt

    from .morphometrics_stats import violin
    for job in jobs:
        annotations = None
        if job["star_col"]:
            labels = job["labels"]
            ka, kb = job.get("pair_keys", ("class_a", "class_b"))
            key = job.get("key") or (lambda r, side: r[ka if side == "a" else kb])
            annotations = [(labels.index(key(r, "a")), labels.index(key(r, "b")),
                            r[job["star_col"]]) for r in job["rows"]
                           if key(r, "a") in labels and key(r, "b") in labels]
        extra = {"figsize": tuple(job["figsize"])} if job.get("figsize") else {}
        violin(job["data"], job["ticks"], title=job["title"], ylabel=job["ylabel"],
               filename=job["filename"], custom_colors=job["colors"],
               separator_after=job.get("separator_after"), annotations=annotations,
               ylim=job.get("ylim"), **extra)
        plt.close("all")


def _as_condition_pair(row):
    """Rename a pairwise_tests row's pair columns for a condition analysis.

    pairwise_tests calls the two groups class_a / class_b (in `violin` they are membrane
    classes). In a condition comparison they are conditions, and `class` already names the
    membrane class of the analysis, so the pair is written condition_a / condition_b, as
    `compare` does.
    """
    renamed = {"condition_a": row.pop("class_a"), "condition_b": row.pop("class_b")}
    renamed.update(row)
    return renamed


def check_regions(regions):
    """Messages for a malformed top-level `regions:` block (empty list = fine)."""
    from .config_utils import unknown_keys
    from .surface_filters import parse_filters

    if regions is None:
        return []
    if not isinstance(regions, dict):
        return ["`regions:` must map names to {class, filters}, e.g. "
                "regions: {Crista: {class: IMM, filters: [\"IMM:OMM_dist>40\"]}}"]
    problems = []
    for name, body in regions.items():
        where = f"region `{name}`"
        if not isinstance(body, dict):
            problems.append(f"{where} must be a mapping of class / filters")
            continue
        msgs = unknown_keys(body, REGION_KEYS, where)
        for m in msgs:
            if "`condition`" in m.split(" in ")[0]:
                m += (" (Regions say where on the membrane; choose the condition in each "
                      "analysis or subset.)")
            problems.append(m)
        if not body.get("class"):
            problems.append(f"{where} has no `class`")
        try:
            parse_filters(body.get("filters"))
        except ValueError as exc:
            problems.append(f"{where}: {exc}")
    return problems


def _region(regions, name, where):
    """The region called `name`, or a ValueError with the closest defined name."""
    from .config_utils import did_you_mean
    if name not in (regions or {}):
        defined = list(regions or {})
        have = (f" Defined regions: {', '.join(map(str, defined))}." if defined
                else " The config has no `regions:` block.")
        raise ValueError(f"{where}: no region named `{name}`."
                         f"{did_you_mean(str(name), [str(d) for d in defined])}{have}")
    return regions[name]


def expand_regions(analyses, regions):
    """Copies of `analyses` with named-region references written out as class + filters.

    * `region: X` on an analysis sets its `class` and puts X's filters first in its own
      `filters` (an analysis's filters add to a region's, never replace them);
    * `subsets: [A, B]` (a list of region names) becomes {A: {region A}, B: {region B}};
    * a subset `{region: X, ...}` takes X's class and filters, plus its own filters.

    Raises ValueError for an unknown region, or a region next to an explicit `class`.
    The result uses only the inline forms, so everything downstream is unchanged.
    """
    out = []
    for i, a in enumerate(analyses or []):
        if not isinstance(a, dict):
            out.append(a)
            continue
        a = dict(a)
        where = f"analysis `{a.get('name', f'#{i + 1}')}`"
        if "region" in a:
            if a.get("compare") == "classes":
                raise ValueError(f"{where}: `region` cannot be used with `compare: "
                                 "classes`; list regions in `subsets:` instead")
            if a.get("class") is not None:
                raise ValueError(f"{where}: set either `region` or `class`, not both "
                                 "(the region already names its class)")
            r = _region(regions, a.pop("region"), where)
            a["class"] = r["class"]
            a["filters"] = list(r.get("filters") or []) + list(a.get("filters") or [])
        spec = a.get("subsets")
        if isinstance(spec, (list, tuple)):
            bad = [x for x in spec if not isinstance(x, str)]
            if bad:
                raise ValueError(f"{where}: a `subsets:` list names regions; {bad[0]!r} is "
                                 "not a name. Use the mapping form for inline subsets.")
            if len(set(spec)) != len(spec):
                raise ValueError(f"{where}: `subsets:` names a region twice")
            spec = {name: {"region": name} for name in spec}
        if isinstance(spec, dict):
            expanded = {}
            for sub_name, body in spec.items():
                if isinstance(body, dict) and "region" in body:
                    body = dict(body)
                    sub_where = f"{where}, subset `{sub_name}`"
                    if body.get("class") is not None:
                        raise ValueError(f"{sub_where}: set either `region` or `class`, "
                                         "not both")
                    r = _region(regions, body.pop("region"), sub_where)
                    body["class"] = r["class"]
                    body["filters"] = (list(r.get("filters") or [])
                                       + list(body.get("filters") or []))
                expanded[sub_name] = body
            a["subsets"] = expanded
        out.append(a)
    return out


def check_settings(comparison, analyses, statistics=None, regions=None):
    """Messages for misspelled or misplaced settings (empty list = all known)."""
    from .config_utils import unknown_keys
    problems = unknown_keys(comparison, COMPARISON_KEYS, "comparison")
    problems += unknown_keys(statistics, STATISTICS_KEYS, "statistics")
    if isinstance(statistics, dict) and "star_cutoffs" in statistics:
        from .morphometrics_stats import star_cutoffs
        try:
            star_cutoffs(statistics["star_cutoffs"])
        except ValueError as exc:
            problems.append(f"statistics.{exc}")
    problems += check_regions(regions)
    for i, a in enumerate(analyses or []):
        if not isinstance(a, dict):
            continue
        name = a.get("name", f"#{i + 1}")
        kind = a.get("compare", "conditions")
        if kind not in ("conditions", "classes"):
            continue   # validate_analyses reports the bad `compare` value itself
        if "subsets" in a:
            problems += unknown_keys(a, SUBSETS_ANALYSIS_KEYS, f"analysis `{name}`")
            continue
        allowed = CLASS_ANALYSIS_KEYS if kind == "classes" else CONDITION_ANALYSIS_KEYS
        for msg in unknown_keys(a, allowed, f"analysis `{name}`"):
            if kind != "classes" and "`classes`" in msg.split(" in ")[0]:
                msg += " (To compare membrane classes, add `compare: classes`.)"
            elif kind == "classes" and "`class`" in msg.split(" in ")[0]:
                msg += " (A `compare: classes` analysis lists `classes: [A, B]`.)"
            problems.append(msg)
    return problems


def check_against_data(ds, analyses, base_filters=None):
    """Messages for analyses whose classes, features or filters the data does not have."""
    from .dataset import explain_missing
    from .surface_filters import parse_filters

    problems = []
    for a in analyses:
        clauses = parse_filters(list(base_filters or []) + list(a.get("filters") or []))
        where = f"analysis `{a['name']}`"
        if a.get("subsets") is not None:
            # Every subset was spelled out, so every one must have data.
            for sub in resolve_subsets(a).subsets:
                sub_clauses = parse_filters(list(base_filters or []) + sub["filters"])
                problems += explain_missing(ds, a["feature"], sub["class"], sub_clauses,
                                            f"{where}, subset `{sub['name']}`")
            continue
        if a.get("compare", "conditions") == "classes":
            per_class = {c: explain_missing(ds, a["feature"], c, clauses, where)
                         for c in dict.fromkeys(a["classes"])}
            unknown = [m for msgs in per_class.values() for m in msgs if "is not one of" in m]
            usable = [c for c, msgs in per_class.items() if not msgs]
            problems += unknown
            if len(usable) < 2 and not unknown:
                problems += [m for msgs in per_class.values() for m in msgs]
        else:
            problems += explain_missing(ds, a["feature"], a["class"], clauses, where)
    return list(dict.fromkeys(problems))


def check_regions_against_data(ds, regions, base_filters=None):
    """Messages for regions whose class or filter columns the data does not have.

    Checked once per region (not once per analysis that uses it), so a typo in a region
    is reported against the region.
    """
    from .dataset import explain_missing
    from .surface_filters import parse_filters

    problems = []
    for name, r in (regions or {}).items():
        clauses = parse_filters(list(base_filters or []) + list(r.get("filters") or []))
        problems += explain_missing(ds, None, r["class"], clauses, f"region `{name}`")
    return problems


def validate_analyses(analyses):
    """Check required fields and duplicate names up front, before any data is loaded."""
    from .morphometrics_stats import SUMMARY_STATISTICS as STATISTICS
    from .surface_filters import parse_filters

    if not analyses:
        raise ValueError("config has no `analyses:` list")
    seen = set()
    for i, a in enumerate(analyses):
        kind = a.get("compare", "conditions")
        if kind not in ("conditions", "classes"):
            raise ValueError(f"analyses[{i}]: compare must be 'conditions' or 'classes'")
        if a.get("center", "median") not in (None, "median", "mean"):
            raise ValueError(f"analyses[{i}]: center must be median, mean or null")
        if a.get("subsets") is not None and kind == "classes":
            raise ValueError(f"analyses[{i}]: use either `subsets:` or `compare: classes`, "
                             "not both (`subsets:` can compare classes too)")
        if a.get("subsets") is not None:
            required = ("name", "feature")
        elif kind == "conditions":
            required = ("name", "class", "feature")
        else:
            required = ("name", "classes", "feature")
        missing = [k for k in required if not a.get(k)]
        if missing:
            raise ValueError(f"analyses[{i}] is missing {', '.join(missing)}")
        if kind == "classes":
            classes = a["classes"]
            least = 1 if a.get("tests") in ("none", []) else 2
            if not isinstance(classes, (list, tuple)) or len(set(classes)) < least:
                raise ValueError(f"analysis {a['name']!r}: `classes` must list at least "
                                 "two different membrane classes")
            for pair in a.get("pairs") or []:
                if len(pair) != 2 or any(c not in classes for c in pair):
                    raise ValueError(f"analysis {a['name']!r}: pairs entry {pair} must "
                                     f"name two of its classes {list(classes)}")
            if a.get("reference") is not None and a["reference"] not in classes:
                raise ValueError(f"analysis {a['name']!r}: reference {a['reference']!r} "
                                 f"is not one of its classes {list(classes)}")
        if a.get("subsets") is not None:
            plan = resolve_subsets(a)                  # raises with the reason
            names = plan.names()
            for pair in a.get("pairs") or []:
                if len(pair) != 2 or any(n not in names for n in pair):
                    raise ValueError(f"analysis {a['name']!r}: pairs entry {pair} must "
                                     f"name two of its subsets {names}")
            if a.get("reference") is not None and a["reference"] not in names:
                raise ValueError(f"analysis {a['name']!r}: reference {a['reference']!r} "
                                 f"is not one of its subsets {names}")
            for sub in plan.subsets:
                parse_filters(sub["filters"])
        if a["name"] in seen:
            raise ValueError(f"duplicate analysis name {a['name']!r}")
        seen.add(a["name"])
        if a.get("statistic", DEFAULT_STATISTIC) not in STATISTICS:
            raise ValueError(f"analysis {a['name']!r}: statistic must be one of "
                             f"{STATISTICS}")
        ylim = a.get("ylim")
        if ylim is not None and not (isinstance(ylim, (list, tuple)) and len(ylim) == 2
                                     and all(isinstance(v, (int, float)) for v in ylim)
                                     and ylim[0] < ylim[1]):
            raise ValueError(f"analysis {a['name']!r}: ylim must be [low, high] with "
                             f"low < high, got {ylim!r}")
        if a.get("stars", "none") not in STARS:
            raise ValueError(f"analysis {a['name']!r}: stars must be one of {STARS}")
        if a.get("colors") is not None and not isinstance(a["colors"], dict):
            raise ValueError(f"analysis {a['name']!r}: colors must map class names to "
                             "colors, e.g. {OMM: '#D55E00', IMM: '#0072B2'}")
        if a.get("ci_statistic", "mean") not in ("mean", "median"):
            raise ValueError(f"analysis {a['name']!r}: ci_statistic must be mean or median")
        bins = a.get("bins", 100)
        if not isinstance(bins, int) or isinstance(bins, bool) or bins < 2:
            raise ValueError(f"analysis {a['name']!r}: bins must be a whole number >= 2")
        fs = a.get("figsize")
        if fs is not None and not (isinstance(fs, (list, tuple)) and len(fs) == 2 and all(
                isinstance(v, (int, float)) and v > 0 for v in fs)):
            raise ValueError(f"analysis {a['name']!r}: figsize must be [width, height] in "
                             f"inches, got {fs!r}")
        if a.get("distribution_statistic", "ks") not in DISTRIBUTION_STATISTICS:
            raise ValueError(f"analysis {a['name']!r}: distribution_statistic must be one of "
                             f"{', '.join(DISTRIBUTION_STATISTICS)}")
        if "paired" in a:
            if not isinstance(a["paired"], bool):
                raise ValueError(f"analysis {a['name']!r}: paired must be true or false")
            if a["paired"] and resolve_subsets(a).kind != "paired":
                raise ValueError(
                    f"analysis {a['name']!r}: `paired: true` needs subsets measured in the "
                    "same tomograms (different classes, or one class split by filters); "
                    "conditions are different tomograms and are always unpaired.")
        parse_filters(a.get("filters"))      # raises on a malformed filter


def collect(ds, feature, label, group, filters=None, split_components=False,
            min_triangles=0, min_area=0.0):
    """Per-unit (values, areas, conditions, units, strata) for one class of one feature."""
    records, _diag = ds.collect_feature(feature, filters=filters,
                                        split_components=split_components,
                                        min_triangles=min_triangles, min_area=min_area)
    values, areas, conds, units, strata = [], [], [], [], []
    for rec_label, unit, stratum, vals, ars in records:
        if rec_label != label:
            continue
        values.append(vals)
        areas.append(ars)
        conds.append(ds.metadata(stratum).get(group))
        units.append(unit)
        strata.append(stratum)
    return values, areas, conds, units, strata


_PCOLS = ("mwu_p", "ttest_p", "ks_p", "wilcoxon_p", "ttest_rel_p", "p_permutation")


def _shared_range(stat, rng, value_arrays):
    """The histogram range for a `peak` summary: the configured one, else one range over
    every unit, so each tomogram's peak is read off the same bins (as `violin` does).
    Without it each surface would be binned over its own min..max and the peaks would
    not be on a common scale."""
    if stat != "peak" or rng is not None:
        return rng
    pooled = np.concatenate([np.asarray(v, dtype=float) for v in value_arrays])
    return (float(pooled.min()), float(pooled.max()))


class SubsetPlan:
    """What an analysis compares, resolved from `subsets:` or a shorthand.

    `kind` is ``"conditions"`` (the usual shorthand: one `class`, the conditions of
    `comparison:`), ``"unpaired"`` (explicit subsets that differ only by `condition`), or
    ``"paired"`` (subsets in the same tomograms that differ by `class` and/or `filters`).
    `subsets` is a list of dicts: name, class, filters (analysis filters + its own),
    condition. `lenient` (the `compare: classes` shorthand) drops a class that lacks the
    feature with a note instead of an error.
    """

    def __init__(self, kind, subsets, lenient=False):
        self.kind, self.subsets, self.lenient = kind, subsets, lenient

    def names(self):
        return [s["name"] for s in self.subsets]


SUBSET_KEYS = ("class", "filters", "condition")


def resolve_subsets(analysis):
    """Turn an analysis into a SubsetPlan, or raise ValueError saying what is wrong.

    The three common comparisons share one structure -- named subsets of triangles
    compared on one feature -- and differ only in what defines each subset:

      * the same class under different conditions (subsets differ by `condition`):
        independent tomograms, so unpaired tests;
      * different classes in the same tomograms (subsets differ by `class`): paired;
      * different filters of one class in the same tomograms (subsets differ by
        `filters`, e.g. IBM vs cristae): paired.

    Subsets that differ in condition AND class/filters are refused: a comparison should
    vary one thing.
    """
    name = analysis.get("name", "?")
    shared_filters = list(analysis.get("filters") or [])
    if analysis.get("subsets") is None:
        if analysis.get("compare") == "classes":
            subs = [{"name": c, "class": c, "filters": shared_filters,
                     "condition": analysis.get("condition")}
                    for c in dict.fromkeys(analysis.get("classes") or [])]
            return SubsetPlan("paired", subs, lenient=True)
        return SubsetPlan("conditions", [])
    spec = analysis["subsets"]
    if not isinstance(spec, dict) or len(spec) < 2:
        raise ValueError(f"analysis {name!r}: `subsets` must name at least two subsets, "
                         "e.g. {IBM: {filters: [\"IMM:OMM_dist<19\"]}, "
                         "Crista: {filters: [\"IMM:OMM_dist>40\"]}}")
    subs = []
    for sub_name, body in spec.items():
        body = body or {}
        if not isinstance(body, dict):
            raise ValueError(f"analysis {name!r}: subset {sub_name!r} must be a mapping "
                             "of class / filters / condition")
        from .config_utils import unknown_keys
        bad = unknown_keys(body, SUBSET_KEYS, f"subset `{sub_name}` of analysis `{name}`")
        if bad:
            raise ValueError("\n  ".join(bad))
        cls = body.get("class", analysis.get("class"))
        if not cls:
            raise ValueError(f"analysis {name!r}: subset {sub_name!r} has no `class` (set "
                             "it on the subset, or once on the analysis)")
        subs.append({"name": str(sub_name), "class": cls,
                     "filters": shared_filters + list(body.get("filters") or []),
                     "condition": body.get("condition", analysis.get("condition"))})
    differ_cond = len({s["condition"] for s in subs}) > 1
    differ_what = len({(s["class"], tuple(s["filters"])) for s in subs}) > 1
    if differ_cond and differ_what:
        raise ValueError(
            f"analysis {name!r}: its subsets differ in condition AND in class or filters. "
            "Compare one thing at a time: either the same class and filters under "
            "different conditions, or different classes/filters within one condition.")
    if not differ_cond and not differ_what:
        raise ValueError(f"analysis {name!r}: its subsets are identical (same class, "
                         "filters and condition); give each a different one.")
    if differ_cond:
        if any(s["condition"] is None for s in subs):
            raise ValueError(f"analysis {name!r}: when subsets differ by condition, each "
                             "must name its `condition`.")
        if len({s["condition"] for s in subs}) != len(subs):
            raise ValueError(f"analysis {name!r}: two subsets name the same condition.")
        return SubsetPlan("unpaired", subs)
    return SubsetPlan("paired", subs)


def _load_stratum(ds, stratum, label):
    """A surface's dataframe by stratum (`tomo`, or `source/tomo` for a MultiDataset)."""
    if hasattr(ds, "members"):
        from .multidataset import split_stratum
        source, tomo = split_stratum(stratum)
        return ds[source].load(tomo, label)
    return ds.load(stratum, label)


def _overlap_warnings(ds, subsets, clauses_by, data, feature, log):
    """Warn when two same-class subsets share triangles, or filter on the feature itself."""
    from .surface_filters import filter_mask

    for i, sa in enumerate(subsets):
        for sb in subsets[i + 1:]:
            if sa["class"] != sb["class"]:
                continue
            common = sorted(set(data[sa["name"]]) & set(data[sb["name"]]))
            shared = total = 0.0
            for stratum in common:
                df = _load_stratum(ds, stratum, sa["class"])
                area = df["area"].to_numpy(dtype=float)
                ma = filter_mask(df, clauses_by[sa["name"]], sa["class"])
                mb = filter_mask(df, clauses_by[sb["name"]], sb["class"])
                shared += float(area[ma & mb].sum())
                total += float(min(area[ma].sum(), area[mb].sum()))
            if shared > 0 and total > 0:
                log(f"  WARNING: subsets {sa['name']} and {sb['name']} share "
                    f"{100 * shared / total:.0f}% of the smaller one's area (their filters "
                    "overlap); shared triangles blur the comparison. Make the filters "
                    "disjoint unless that is intended.")
    # Subsets defined by different filters on the compared feature differ in it by
    # construction (e.g. comparing OMM_dist between OMM_dist<19 and OMM_dist>40).
    on_feature = {s["name"]: frozenset(c["spec"] for c in clauses_by[s["name"]]
                                       if c["prop"] == feature) for s in subsets}
    if len(set(on_feature.values())) > 1:
        log(f"  WARNING: the subsets are defined by different filters on `{feature}`, the "
            "feature being compared, so they differ in it by construction; the test "
            "cannot tell you anything new about it.")


def _pool_by_tomogram(values, areas, strata, keep):
    """[(values, areas)] per tomogram, pooling the units (organelles) at indices `keep`."""
    per_tomo = {}
    for i in keep:
        v, a = per_tomo.setdefault(strata[i], ([], []))
        v.append(values[i])
        a.append(areas[i])
    return [(np.concatenate(v), np.concatenate(a)) for v, a in per_tomo.values()]


def _tomogram_ci(pooled, ci_stat):
    """Cluster CI over per-tomogram (values, areas), or None with fewer than 2 tomograms."""
    from .spatial_stats import cluster_t_interval
    if len(pooled) < 2:
        return None
    return cluster_t_interval([p[0] for p in pooled], [p[1] for p in pooled],
                              statistic=ci_stat)


def _put_ci(row, tag, ci):
    """mean_<tag>, ci_<tag>_low, ci_<tag>_high from a CI dict (NaN when there is none)."""
    row[f"mean_{tag}"] = ci["estimate"] if ci else np.nan
    row[f"ci_{tag}_low"] = ci["ci_low"] if ci else np.nan
    row[f"ci_{tag}_high"] = ci["ci_high"] if ci else np.nan


def _adj_phrase(row, correction):
    """', holm-adj 0.0123' for a pooled row that has an adjusted p, else ''."""
    return (f", {correction}-adj {row['p_permutation_adj']:.4f}"
            if "p_permutation_adj" in row else "")


class _Run:
    """Settings shared by every analysis of one run (see `run_batch`)."""

    def __init__(self, **kw):
        self.__dict__.update(kw)

    @property
    def analysis_correction(self):
        """The correction applied inside each analysis (None when the batch is the family)."""
        return self.correction if self.correction_family == "analysis" else None


def _unit_row(analysis, unit, tomogram, cls, filt, condition, subset, within, stat, value):
    """One row of units.csv: a plotted point and the value it shows."""
    return {"analysis": analysis, "unit": unit, "tomogram": tomogram, "class": cls,
            "filter": filt, "condition": condition, "subset": subset, "within": within,
            "statistic": stat, "value": value}


def _short_list(names, n=6):
    """'a, b, c' -- or the first `n` and a count of the rest."""
    names = [str(x) for x in names]
    return ", ".join(names[:n]) + (f" and {len(names) - n} more" if len(names) > n else "")


def _wilcoxon_floor_note(row, n_tests, correction, star_cutoffs):
    """Why a paired summary test cannot reach significance with this few tomograms.

    The smallest two-sided Wilcoxon signed-rank p with n pairs is 2 / 2^n (every
    tomogram differs in the same direction); a correction over m tests multiplies the
    smallest p by up to m. Returns None when significance is reachable.
    """
    from .morphometrics_stats import star_cutoffs as _cutoffs
    n = int(row.get("n_pairs") or 0)
    if n < 1:
        return None
    alpha = _cutoffs(star_cutoffs)[0]
    floor = 2.0 / 2 ** n
    corrected = correction not in (None, "none") and n_tests > 1
    best = min(1.0, floor * n_tests) if corrected else floor
    if best < alpha:
        return None
    return (f"with {n} tomogram(s) with both, the smallest possible Wilcoxon p is "
            f"{floor:.3g}" + (f" ({best:.3g} after correcting over {n_tests})"
                              if corrected else "")
            + f", so it cannot reach p < {alpha:g}.")


def _clustered(icc, deff):
    """Whether organelles cluster enough by tomogram to warn about flat tests: ICC of
    0.5 or more, or a design effect of 1.5 or more (the effective sample is at most
    two-thirds of the organelle count)."""
    return (icc == icc and icc >= 0.5) or (deff == deff and deff >= 1.5)


def _clustering(values, strata, name, log):
    """Organelle counts, ICC and design effect for one subset; logs a warning if high.

    The design effect 1 + (m - 1) * ICC (m organelles per tomogram on average) is how
    many times smaller the effective sample is than the organelle count.
    """
    from .spatial_stats import intraclass_correlation
    n_units, n_tomos = len(values), len(set(strata))
    icc = intraclass_correlation(values, strata) if n_tomos > 1 else float("nan")
    m = n_units / n_tomos if n_tomos else float("nan")
    deff = 1 + (m - 1) * icc if icc == icc else float("nan")
    n_eff = n_units / deff if deff == deff and deff > 0 else float("nan")
    log(f"  {name}: {n_units} organelles in {n_tomos} tomograms, ICC = {icc:.2f}"
        + (f" (design effect {deff:.1f}: worth about {n_eff:.0f} independent organelles)"
           if deff == deff else ""))
    if _clustered(icc, deff):
        log(f"  WARNING: {name}'s organelles cluster by tomogram (ICC {icc:.2f}), so tests "
            "that treat them as independent overstate significance. Drop "
            "--split-components to test one value per tomogram.")
    return {"n_organelles": n_units, "n_tomograms": n_tomos, "icc": icc,
            "design_effect": deff, "n_effective": n_eff}


def _unpaired_subset_tests(run, analysis, present, pairs, data, summaries, stratum_of,
                           describe_pair, violin_job, colors, condition, tests, unit_word,
                           dist):
    """`paired: false`: test subsets of the same tomograms as independent groups."""
    from .morphometrics_stats import apply_correction, histogram, pairwise_tests
    from .spatial_stats import permutation_test

    log, name, feature = run.log, analysis["name"], analysis["feature"]
    correction = run.analysis_correction
    stat = analysis.get("statistic", DEFAULT_STATISTIC)
    rng = analysis.get("range")
    wanted_set = {frozenset(p) for p in pairs}
    summary_tests = []
    if tests:
        lists = [list(summaries[n].values()) for n in present]
        for r in pairwise_tests(lists, present, cutoffs=run.star_cutoffs):
            if frozenset((r["class_a"], r["class_b"])) not in wanted_set:
                continue
            a_, b_ = r.pop("class_a"), r.pop("class_b")
            summary_tests.append(describe_pair(r, a_, b_))
        if correction:
            apply_correction(summary_tests, correction, cutoffs=run.star_cutoffs)
        _drop_unselected(summary_tests, tests, "conditions")
    if violin_job is not None:
        violin_job["rows"] = summary_tests
    test_rows = []
    for row in summary_tests:
        row.update({"analysis": name, "level": f"per_{unit_word}_summary",
                    "feature": feature, "condition": condition or "all"})
        test_rows.append(row)
        log(f"  {row['subset_a']} vs {row['subset_b']} (per-{unit_word} {stat}, unpaired): "
            f"{row['mean_a']:.4g} vs {row['mean_b']:.4g}" + _log_tests(row, correction))
    if "permutation" not in tests:
        log("  (distribution-level permutation skipped: not in this analysis's `tests`)")
        return test_rows

    if run.plots and rng:
        hist_data, hist_areas = [], []
        for n in present:
            v = np.concatenate([x[0] for x in data[n].values()])
            a = np.concatenate([x[1] for x in data[n].values()])
            hist_data.append(v)
            hist_areas.append(a / a.sum())
        histogram(hist_data, hist_areas, present, title=analysis.get("title", name),
                  xlabel=analysis.get("xlabel", feature),
                  filename=os.path.join(run.output_dir, f"{name}_hist.svg"), bins=100,
                  range=rng, custom_colors=colors,
                  custom_colors_light=[c[:3] + [0.3] for c in colors])

    ci_stat = analysis.get("ci_statistic", "mean")
    perm_rows = []
    for na, nb in pairs:
        ua, ub = list(data[na]), list(data[nb])
        perm = permutation_test(
            [data[na][u][0] for u in ua] + [data[nb][u][0] for u in ub],
            [na] * len(ua) + [nb] * len(ub), statistic=dist,
            unit_weights=[data[na][u][1] for u in ua] + [data[nb][u][1] for u in ub],
            strata=None, reps=run.reps, seed=run.seed,
            exact=None if run.comparison.get("exact", True) else False)
        row = describe_pair({"analysis": name, "level": "pooled_distribution_permutation",
                             "feature": feature, "condition": condition or "all",
                             dist: perm["observed"], "p_permutation": perm["p_value"],
                             "p_floor": perm["min_possible_p"],
                             "at_floor": perm["p_value"] <= perm["min_possible_p"] + 1e-12,
                             "exact": perm["exact"], "n_units_a": len(ua),
                             "n_units_b": len(ub), "ci_statistic": ci_stat}, na, nb)
        for tag, n, units in (("a", na, ua), ("b", nb, ub)):
            vals = [data[n][u][0] for u in units]
            ars = [data[n][u][1] for u in units]
            _put_ci(row, tag, _tomogram_ci(_pool_by_tomogram(
                vals, ars, [stratum_of[u] for u in units], range(len(units))), ci_stat))
        perm_rows.append(row)
    if correction and perm_rows:
        apply_correction(perm_rows, correction, pcols=("p_permutation",))
    for row in perm_rows:
        log(f"  {row['subset_a']} vs {row['subset_b']} (pooled, unpaired): "
            f"{_DIST_LABEL[dist]}={row[dist]:{'.3f' if dist == 'ks' else '.3g'}}  "
            f"p={row['p_permutation']:.4f}{_adj_phrase(row, correction)} "
            f"(floor {row['p_floor']:.3g}{', exact' if row['exact'] else ''})")
        test_rows.append(row)
    return test_rows


def _run_paired_analysis(run, analysis, plan):
    """Comparison of subsets measured in the same tomograms.

    Subsets differ by class (OMM vs IMM) and/or filters (IBM vs cristae of the IMM).
    Each tomogram contributes every subset, so by default the tests are paired: Wilcoxon
    signed-rank / paired t on per-tomogram summaries, and a permutation test that swaps
    the subset labels within tomograms. Each pair uses the tomograms that have both
    subsets; the ones left out are named in the log.

    With `paired: false` the subsets are tested as independent groups instead
    (Mann-Whitney / Welch / KS on per-unit summaries, and a flat permutation of the unit
    labels). With --split-components the unit is then the organelle, and each subset's
    intraclass correlation (ICC) says how far that independence assumption holds.
    Returns (summary_rows, test_rows); with a batch-wide correction the p-values are
    left unadjusted here.
    """
    from matplotlib.colors import to_rgba

    from . import surface_filters as sf
    from .morphometrics_stats import summary_statistic
    from .morphometrics_stats import apply_correction, histogram, paired_tests
    from .spatial_stats import paired_permutation_test

    ds, log, group = run.ds, run.log, run.group
    paired = is_paired(analysis, plan)
    split = run.split_components and not paired
    unit_word = "organelle" if split else "tomogram"
    dist = distribution_statistic(analysis, run.comparison)
    correction = run.analysis_correction
    star_col = star_column(analysis, run.comparison)
    tests = selected_tests(analysis, run.comparison)
    name, feature = analysis["name"], analysis["feature"]
    subsets = plan.subsets
    stat = analysis.get("statistic", DEFAULT_STATISTIC)
    rng = analysis.get("range")
    title = analysis.get("title", name)
    ci_stat = analysis.get("ci_statistic", "mean")
    conditions = {s["condition"] for s in subsets}
    condition = next(iter(conditions))
    where = f"condition {condition}" if condition else "all tomograms"
    clauses_by = {s["name"]: sf.parse_filters(list(run.base_filters or []) + s["filters"])
                  for s in subsets}
    described = {n: sf.describe(c) for n, c in clauses_by.items()}

    def label_of(s):
        same_class = len({x["class"] for x in subsets}) == 1
        same_filter = len({described[x["name"]] for x in subsets}) == 1
        if s["name"] == s["class"] and same_filter:
            return s["name"]
        bits = [] if same_class else [s["class"]]
        if not same_filter and described[s["name"]]:
            bits.append(described[s["name"]])
        return f"{s['name']} ({', '.join(bits)})" if bits else s["name"]

    log(f"\n=== {title} [{' vs '.join(label_of(s) for s in subsets)}: {feature}, {where}; "
        + ("paired by tomogram] ===" if paired else f"unpaired, one point per {unit_word}] ==="))
    if run.split_components and paired:
        log("  NOTE: subsets are paired by tomogram, so --split-components is ignored here.")

    # Pool each subset per tomogram (organelles of different subsets are not paired), or
    # keep each organelle when an unpaired analysis splits components.
    collected = {}
    data = {s["name"]: {} for s in subsets}           # subset -> {unit: (values, areas)}
    stratum_of = {}                                   # unit -> its tomogram
    for s in subsets:
        key = tuple(c["spec"] for c in clauses_by[s["name"]])
        if key not in collected:
            collected[key] = ds.collect_feature(
                feature, filters=clauses_by[s["name"]], split_components=split,
                min_triangles=analysis.get("min_triangles", run.min_triangles),
                min_area=analysis.get("min_area", run.min_area))[0]
        for label, unit, stratum, vals, ars in collected[key]:
            if label != s["class"]:
                continue
            if condition is not None and ds.metadata(stratum).get(group) != condition:
                continue
            data[s["name"]][unit] = (vals, ars)
            stratum_of[unit] = stratum
    missing = [s["name"] for s in subsets if not data[s["name"]]]
    if missing:
        log(f"  no surfaces with '{feature}' for {', '.join(missing)} -- dropped.")
    subsets = [s for s in subsets if data[s["name"]]]
    present = [s["name"] for s in subsets]
    if len(present) < (2 if tests else 1):
        log("  fewer than two subsets have data -- skipping.")
        return [], []
    log(f"  {unit_word}s: " + ", ".join(f"{n}={len(data[n])}" for n in present))
    if not split:
        _overlap_warnings(ds, subsets, clauses_by, data, feature, log)
    by_name = {s["name"]: s for s in subsets}

    peak_range = _shared_range(stat, rng, [v for n in present for v, _a in data[n].values()])
    bins = analysis.get("bins", 100)
    summaries = {n: {t: summary_statistic(v, a, stat, bins=bins, bin_range=peak_range)
                     for t, (v, a) in data[n].items()} for n in present}
    palette = analysis.get("colors") or {}
    colors = [list(to_rgba(palette.get(n, _PALETTE[i % len(_PALETTE)]), alpha=0.9))
              for i, n in enumerate(present)]
    violin_job = None
    if run.plots:
        violin_job = {"data": [list(summaries[n].values()) for n in present],
                      "ticks": present, "labels": present, "title": title,
                      "ylabel": analysis.get("xlabel", feature),
                      "filename": os.path.join(run.output_dir, f"{name}_violin.svg"),
                      "colors": colors, "star_col": star_col, "rows": [],
                      "ylim": analysis.get("ylim"), "pair_keys": ("subset_a", "subset_b"),
                      "figsize": analysis.get("figsize")}
        run.violins.append(violin_job)

    summary_rows = []
    for n in present:
        vals = np.asarray(list(summaries[n].values()), dtype=float)
        row = {"analysis": name, "subset": n, "class": by_name[n]["class"],
               "feature": feature, "filter": described[n], "statistic": stat,
               "condition": condition or "all"}
        if split:
            row.update(_clustering(list(summaries[n].values()),
                                   [stratum_of[u] for u in summaries[n]], n, log))
        else:
            row["n_tomograms"] = len(vals)
        row.update({"mean": vals.mean(), "sd": vals.std(ddof=1) if len(vals) > 1 else np.nan})
        summary_rows.append(row)
        for unit, value in summaries[n].items():
            run.unit_rows.append(_unit_row(name, unit, stratum_of[unit], by_name[n]["class"],
                                           described[n], condition or "all", n, None,
                                           stat, value))

    if analysis.get("pairs"):
        pairs = [tuple(p) for p in analysis["pairs"] if p[0] in present and p[1] in present]
    elif analysis.get("reference") in present:
        ref = analysis["reference"]
        pairs = [(ref, n) for n in present if n != ref]
    else:
        pairs = list(combinations(present, 2))

    def describe_pair(row, a, b):
        """subset_a/subset_b first, then each side's class and filter."""
        out = {"subset_a": a, "subset_b": b}
        out.update(row)
        out.update(class_a=by_name[a]["class"], class_b=by_name[b]["class"],
                   filter_a=described[a], filter_b=described[b])
        return out

    if not paired:
        return summary_rows, _unpaired_subset_tests(
            run, analysis, present, pairs, data, summaries, stratum_of, describe_pair,
            violin_job, colors, condition, tests, unit_word, dist)

    test_rows = []
    summary_tests = ([describe_pair({k: v for k, v in r.items()
                                     if k not in ("class_a", "class_b")},
                                    r["class_a"], r["class_b"])
                      for r in paired_tests(summaries, pairs, cutoffs=run.star_cutoffs)]
                     if tests else [])
    if violin_job is not None:
        violin_job["rows"] = summary_tests
    if correction:
        apply_correction(summary_tests, correction, pcols=("wilcoxon_p", "ttest_rel_p"),
                         cutoffs=run.star_cutoffs)
    _drop_unselected(summary_tests, tests, "paired")
    for row in summary_tests:
        a_, b_ = row["subset_a"], row["subset_b"]
        only_a = sorted(set(summaries[a_]) - set(summaries[b_]))
        only_b = sorted(set(summaries[b_]) - set(summaries[a_]))
        row.update({"analysis": name, "level": "per_tomogram_paired_summary",
                    "feature": feature, "condition": condition or "all",
                    "n_only_a": len(only_a), "n_only_b": len(only_b)})
        test_rows.append(row)
        log(f"  {row['subset_a']} vs {row['subset_b']} (per-tomogram {stat}, "
            f"{row['n_pairs']} pairs): diff {row['mean_diff']:.4g}"
            + _log_tests(row, correction))
        for side, only, other in ((a_, only_a, b_), (b_, only_b, a_)):
            if only:
                log(f"      left out: {len(only)} tomogram(s) with {side} but no {other} "
                    f"({_short_list(only)})")
        note = _wilcoxon_floor_note(row, len(summary_tests), correction, run.star_cutoffs)
        if note and "wilcoxon" in tests:
            log("      NOTE: " + note)

    if "permutation" not in tests:
        log("  (distribution-level permutation skipped: this analysis compares a "
            "per-tomogram summary, not the pooled distribution)")
        return summary_rows, test_rows

    if run.plots and rng:
        hist_data, hist_areas = [], []
        for n in present:
            v = np.concatenate([x[0] for x in data[n].values()])
            a = np.concatenate([x[1] for x in data[n].values()])
            hist_data.append(v)
            hist_areas.append(a / a.sum())
        histogram(hist_data, hist_areas, present, title=title,
                  xlabel=analysis.get("xlabel", feature),
                  filename=os.path.join(run.output_dir, f"{name}_hist.svg"), bins=100,
                  range=rng, custom_colors=colors,
                  custom_colors_light=[c[:3] + [0.3] for c in colors])

    perm_rows = []
    for na, nb in pairs:
        common = sorted(set(data[na]) & set(data[nb]))
        if not common:
            log(f"  {na} vs {nb}: no tomogram has both -- skipping.")
            continue
        perm = paired_permutation_test(
            [data[na][t][0] for t in common], [data[nb][t][0] for t in common],
            [data[na][t][1] for t in common], [data[nb][t][1] for t in common],
            statistic=dist, reps=run.reps, seed=run.seed,
            center=analysis.get("center", "median"))
        row = describe_pair({"analysis": name,
                             "level": "pooled_distribution_paired_permutation",
                             "feature": feature, "condition": condition or "all",
                             dist: perm["observed"],
                             f"{dist}_uncentered": perm["observed_uncentered"],
                             "center": perm["center"], "p_permutation": perm["p_value"],
                             "p_floor": perm["min_possible_p"],
                             "at_floor": perm["p_value"] <= perm["min_possible_p"] + 1e-12,
                             "exact": perm["exact"], "n_pairs": perm["n_pairs"],
                             "ci_statistic": ci_stat}, na, nb)
        # Per-subset CIs over the paired tomograms, and a CI on the paired difference.
        cis = {n: _tomogram_ci([data[n][t] for t in common], ci_stat) for n in (na, nb)}
        _put_ci(row, "a", cis[na])
        _put_ci(row, "b", cis[nb])
        if len(common) >= 2:
            from scipy.stats import t as t_dist
            d = np.array(cis[na]["unit_values"]) - np.array(cis[nb]["unit_values"])
            half = t_dist.ppf(0.95, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
            row.update(diff=float(d.mean()), diff_ci_low=float(d.mean() - half),
                       diff_ci_high=float(d.mean() + half))
        perm_rows.append(row)
    if correction and perm_rows:
        apply_correction(perm_rows, correction, pcols=("p_permutation",))
    for row in perm_rows:
        diff = (f"; {ci_stat} diff {row['diff']:.4g} [{row['diff_ci_low']:.4g}, "
                f"{row['diff_ci_high']:.4g}]" if "diff" in row else "")
        log(f"  {row['subset_a']} vs {row['subset_b']} (pooled, paired): "
            f"{_DIST_LABEL[dist]}={row[dist]:{'.3f' if dist == 'ks' else '.3g'}}  "
            f"p={row['p_permutation']:.4f}{_adj_phrase(row, correction)} "
            f"(floor {row['p_floor']:.3g}{', exact' if row['exact'] else ''}){diff}"
            + ("  <-- AT FLOOR: needs more tomograms" if row["at_floor"] else ""))
        test_rows.append(row)
    if run.plots:
        import matplotlib.pyplot as plt
        plt.close("all")
    return summary_rows, test_rows


def _run_condition_analysis(run, analysis, plan):
    """One class (or region) compared across conditions, or across unpaired subsets.

    The tomograms of each condition are independent, so the summary tests are unpaired
    (Mann-Whitney / Welch / KS on per-unit summaries) and the pooled test permutes the
    condition label across tomograms. Returns (summary_rows, test_rows).
    """
    from matplotlib.colors import to_rgba

    from . import surface_filters as sf
    from .morphometrics_stats import summary_statistic
    from .morphometrics_stats import apply_correction, histogram, pairwise_tests
    from .spatial_stats import permutation_test

    ds, log, group, comparison = run.ds, run.log, run.group, run.comparison
    conditions, correction = run.conditions, run.analysis_correction
    unit_word = run.unit_word
    dist = distribution_statistic(analysis, comparison)
    summary_rows, test_rows = [], []

    # Condition comparison: the run's conditions, or this analysis's own subsets.
    names, shorts = run.names, run.shorts
    colors, colors_light, reference = run.colors, run.colors_light, run.reference
    comp = comparison
    label = analysis.get("class")
    own_filters = list(analysis.get("filters") or [])
    if plan.kind == "conditions" and ("pairs" in analysis or "reference" in analysis):
        # This analysis chooses its own comparisons. Precedence: analysis `pairs` >
        # analysis `reference` > comparison `pairs` > comparison `reference` > all;
        # `reference: null` on an analysis means every pair.
        comp = {k: v for k, v in comparison.items() if k not in ("pairs", "reference")}
        if analysis.get("pairs"):
            comp["pairs"] = analysis["pairs"]
        reference = analysis.get("reference")
        if reference not in run.names:
            reference = None
    if plan.kind == "unpaired":
        subs = [x for x in plan.subsets
                if conditions is None or x["condition"] in conditions]
        if len(subs) < 2:
            return summary_rows, test_rows
        label, own_filters = subs[0]["class"], subs[0]["filters"]
        to_cond = {x["name"]: x["condition"] for x in subs}
        run_color = {c["name"]: c["color"] for c in comparison["_conditions"]}
        palette = analysis.get("colors") or {}
        names = [x["condition"] for x in subs]
        shorts = [x["name"] for x in subs]
        hexes = [palette.get(x["name"], run_color.get(x["condition"],
                                                      _PALETTE[i % len(_PALETTE)]))
                 for i, x in enumerate(subs)]
        colors = [list(to_rgba(h, alpha=0.9)) for h in hexes]
        colors_light = [list(to_rgba(h, alpha=0.3)) for h in hexes]
        reference = to_cond.get(analysis.get("reference"))
        comp = {k: v for k, v in comparison.items()
                if k not in ("pairs", "reference", "separator_after")}
        if analysis.get("pairs"):
            comp["pairs"] = [[to_cond[a], to_cond[b]] for a, b in analysis["pairs"]
                             if a in to_cond and b in to_cond]
    name = analysis["name"]
    feature = analysis["feature"]
    clauses = sf.parse_filters(list(run.base_filters or []) + own_filters)
    stat = analysis.get("statistic", DEFAULT_STATISTIC)
    rng = analysis.get("range")
    title = analysis.get("title", name)

    log(f"\n=== {title} "
        f"[{label}.{feature}{', ' + sf.describe(clauses) if clauses else ''}] ===")

    values, areas, conds, units, strata = collect(
        ds, feature, label, group, filters=clauses, split_components=run.split_components,
        min_triangles=analysis.get("min_triangles", run.min_triangles),
        min_area=analysis.get("min_area", run.min_area))
    if not values:
        log("  no surfaces carry this feature -- skipping.")
        return summary_rows, test_rows

    # Keep only the conditions in play, preserving the configured order.
    keep = [i for i, c in enumerate(conds) if c in names]
    values = [values[i] for i in keep]
    areas = [areas[i] for i in keep]
    conds = [conds[i] for i in keep]
    units = [units[i] for i in keep]
    strata = [strata[i] for i in keep]

    # `within: <group>`: compare conditions only among tomograms that share a level of
    # another group (e.g. treatment within each morphology). Each (condition, level)
    # becomes one violin; pairs are formed inside each level only, and all of the
    # analysis's tests across levels are one correction family.
    within_group = (analysis["within"] if "within" in analysis
                    else comparison.get("within"))
    split_of, within_wanted, within_all, separators = None, [], [], None
    if within_group:
        from .multidataset import _group_buckets
        lv = [ds.metadata(st).get(within_group) for st in strata]
        missing = sum(1 for x in lv if x is None)
        if missing:
            log(f"  {missing} unit(s) have no `{within_group}` level -- left out.")
        split_of, new = {}, ([], [], [], [])
        separators = []
        for level in _group_buckets(ds, within_group):
            here = [n for n in names
                    if any(c == n and lv[i] == level for i, c in enumerate(conds))]
            if len(here) < 2:
                log(f"  {within_group}={level}: fewer than two conditions present -- "
                    "skipped.")
                continue
            for n in here:
                i = names.index(n)
                k = f"{n} [{level}]"
                split_of[k] = (n, level)
                for lst, val in zip(new, (k, f"{shorts[i]}\n{level}", colors[i],
                                          colors_light[i])):
                    lst.append(val)
            separators.append(len(new[0]))
            within_wanted += [(f"{a} [{level}]", f"{b} [{level}]")
                              for a, b in _pairs(comp, here, reference)]
            within_all += [(f"{a} [{level}]", f"{b} [{level}]")
                           for a, b in combinations(here, 2)]
        separators = separators[:-1] or None
        keep = [i for i, (c, x) in enumerate(zip(conds, lv)) if f"{c} [{x}]" in split_of]
        values = [values[i] for i in keep]
        areas = [areas[i] for i in keep]
        units = [units[i] for i in keep]
        strata = [strata[i] for i in keep]
        conds = [f"{conds[i]} [{lv[i]}]" for i in keep]
        names, shorts, colors, colors_light = (list(x) for x in new)

    def split_pair(row):
        """Composite (condition, level) names back to condition_a/b + `within`."""
        if split_of:
            (ca, la), (cb, _lb) = split_of[row["condition_a"]], split_of[row["condition_b"]]
            row["condition_a"], row["condition_b"] = ca, cb
            row["within"] = f"{within_group}={la}"
        return row

    present = [n for n in names if n in set(conds)]
    counts = Counter(conds)
    log("  units: " + ", ".join(f"{n}={counts[n]}" for n in present))
    if len(present) < 2:
        log("  fewer than two conditions present -- skipping.")
        return summary_rows, test_rows

    # ---- per-unit summary level (violin) ----
    by_condition = {n: [] for n in present}
    peak_range = _shared_range(stat, rng, values)
    subset_of = ({x["condition"]: x["name"] for x in plan.subsets}
                 if plan.kind == "unpaired" else {})
    filt = sf.describe(clauses)
    for v, a, c, u, st in zip(values, areas, conds, units, strata):
        value = summary_statistic(v, a, stat, bins=analysis.get("bins", 100),
                                  bin_range=peak_range)
        by_condition[c].append(value)
        cond, level = split_of[c] if split_of else (c, None)
        run.unit_rows.append(_unit_row(name, u, st, label, filt, cond, subset_of.get(cond),
                                       f"{within_group}={level}" if level else None,
                                       stat, value))
    summaries = [by_condition[n] for n in present]
    idx = [names.index(n) for n in present]

    violin_job = None
    if run.plots:
        # Drawn at the end of the run, once every p-value has its final correction.
        violin_job = {"data": summaries, "ticks": [shorts[i] for i in idx],
                      "labels": present, "title": title,
                      "ylabel": analysis.get("xlabel", feature),
                      "filename": os.path.join(run.output_dir, f"{name}_violin.svg"),
                      "colors": [colors[i] for i in idx],
                      "separator_after": (separators if split_of
                                          else comp.get("separator_after")),
                      "star_col": star_column(analysis, comparison), "rows": [],
                      "ylim": analysis.get("ylim"),
                      "pair_keys": ("condition_a", "condition_b"),
                      "figsize": analysis.get("figsize")}
        if split_of:
            violin_job["key"] = (lambda r, side: f"{r['condition_' + side]} "
                                 f"[{r['within'].split('=', 1)[1]}]")
        run.violins.append(violin_job)

    for n in present:
        vals = np.asarray(by_condition[n], dtype=float)
        row = {"analysis": name, "class": label, "feature": feature,
               "filter": sf.describe(clauses), "statistic": stat,
               "condition": split_of[n][0] if split_of else n}
        if split_of:
            row["within"] = f"{within_group}={split_of[n][1]}"
        row.update({f"n_{unit_word}s": len(vals), "mean": vals.mean(),
                    "sd": vals.std(ddof=1) if len(vals) > 1 else np.nan})
        summary_rows.append(row)

    wanted = within_wanted if split_of else _pairs(comp, present, reference)
    wanted_set = {frozenset(p) for p in wanted}
    # Both levels test the same comparisons: `pairs`, else each condition vs
    # `reference`, else every pair. `all_summary_pairs: true` keeps every pair at the
    # summary level (the behavior before 2.0.0b7), for reproducing older results.
    all_pairs = comp.get("all_summary_pairs", False) and not comp.get("pairs")
    summary_set = ({frozenset(p) for p in within_all} if split_of and all_pairs
                   else None if all_pairs else wanted_set)
    tests = selected_tests(analysis, comparison)
    summary_tests = [_as_condition_pair(row)
                     for row in pairwise_tests(summaries, present, cutoffs=run.star_cutoffs)
                     if summary_set is None
                     or frozenset((row["class_a"], row["class_b"])) in summary_set
                     ] if tests else []
    if correction:
        apply_correction(summary_tests, correction, cutoffs=run.star_cutoffs)
    _drop_unselected(summary_tests, tests, "conditions")
    if violin_job is not None:
        # Brackets only for the comparisons the design asks for (reference / pairs).
        violin_job["rows"] = [r for r in summary_tests
                              if frozenset((r["condition_a"], r["condition_b"]))
                              in wanted_set]
    for row in summary_tests:
        split_pair(row)
        row.update({"analysis": name, "level": f"per_{unit_word}_summary"})
        test_rows.append(row)
        log(f"  {row['condition_a']} vs {row['condition_b']} (per-{unit_word} {stat}): "
            f"{row['mean_a']:.4g} vs {row['mean_b']:.4g}" + _log_tests(row, correction))

    # ---- pooled-distribution level ----
    # The pooled distributions do not depend on `statistic`, so a spread (`std`)
    # analysis would only duplicate the location analysis on the same feature+filter
    # under a misleading name; its comparison lives at the summary level above.
    if "permutation" not in tests:
        log("  (distribution-level permutation skipped: "
            + ("not in this analysis's `tests`)" if analysis.get("distribution_test",
                                                                 stat != "std")
               else "this analysis compares a per-unit summary, not the pooled "
                    "distribution)"))
        return summary_rows, test_rows

    if run.plots and rng:
        hist_data, hist_areas = [], []
        for n in present:
            sel = [i for i, c in enumerate(conds) if c == n]
            hist_data.append(np.concatenate([values[i] for i in sel]))
            pooled_area = np.concatenate([areas[i] for i in sel])
            hist_areas.append(pooled_area / pooled_area.sum())
        histogram(hist_data, hist_areas, [shorts[i] for i in idx], title=title,
                  xlabel=analysis.get("xlabel", feature),
                  filename=os.path.join(run.output_dir, f"{name}_hist.svg"),
                  bins=100, range=rng,
                  custom_colors=[colors[i] for i in idx],
                  custom_colors_light=[colors_light[i] for i in idx])

    ci_stat = analysis.get("ci_statistic", "mean")
    perm_rows = []
    for a_name, b_name in wanted:
        sel = [i for i, c in enumerate(conds) if c in (a_name, b_name)]
        perm = permutation_test(
            [values[i] for i in sel], [conds[i] for i in sel], statistic=dist,
            unit_weights=[areas[i] for i in sel],
            strata=([strata[i] for i in sel] if run.split_components else None),
            reps=run.reps, seed=run.seed,
            exact=None if comp.get("exact", True) else False)

        # CIs: the unit is always the tomogram, even when organelles are test units.
        cis = {n: _tomogram_ci(_pool_by_tomogram(
                   values, areas, strata, [i for i, c in enumerate(conds) if c == n]),
                   ci_stat)
               for n in (a_name, b_name)}

        at_floor = perm["p_value"] <= perm["min_possible_p"] + 1e-12
        row = {"analysis": name, "level": "pooled_distribution_permutation",
               "class": label, "feature": feature, "filter": sf.describe(clauses),
               "condition_a": a_name, "condition_b": b_name,
               dist: perm["observed"], "p_permutation": perm["p_value"],
               "p_floor": perm["min_possible_p"], "at_floor": at_floor,
               "exact": perm["exact"],
               "n_units_a": perm["n_units_a"], "n_units_b": perm["n_units_b"],
               "n_tomograms_a": perm["n_blocks_a"], "n_tomograms_b": perm["n_blocks_b"],
               "ci_statistic": ci_stat}
        _put_ci(row, "a", cis[a_name])
        _put_ci(row, "b", cis[b_name])
        perm_rows.append((row, cis))

    if correction:
        apply_correction([r for r, _ in perm_rows], correction, pcols=("p_permutation",))
    for row, cis in perm_rows:
        log(f"  {row['condition_a']} vs {row['condition_b']} (pooled): "
            f"{_DIST_LABEL[dist]}={row[dist]:{'.3f' if dist == 'ks' else '.3g'}}  "
            f"p={row['p_permutation']:.4f}{_adj_phrase(row, correction)} "
            f"(floor {row['p_floor']:.3g}{', exact' if row['exact'] else ''})"
            + ("  <-- AT FLOOR: needs more tomograms" if row["at_floor"] else ""))
        for n in (row["condition_a"], row["condition_b"]):
            ci = cis[n]
            log(f"      {ci_stat} {n}: "
                + (f"{ci['estimate']:.4g} [{ci['ci_low']:.4g}, {ci['ci_high']:.4g}]"
                   if ci else "n/a (<2 tomograms)"))
        test_rows.append(split_pair(row))
    if run.plots:
        import matplotlib.pyplot as plt
        plt.close("all")
    return summary_rows, test_rows


def run_batch(ds, comparison, analyses, output_dir, only=None, conditions=None,
              split_components=False, reps=5000, seed=0, plots=True, base_filters=None,
              correction="holm", correction_family="analysis", log=print, star_cutoffs=None,
              min_triangles=0, min_area=0.0, report_title="compare_batch report"):
    """Run every analysis; return (summary_df, tests_df) and write them to output_dir.

    p-values are adjusted for multiple comparisons with `correction` (see
    `morphometrics_stats.adjust_pvalues`) over a family set by `correction_family`:
    ``analysis`` -- the pairs tested within each analysis, separately per test and per
    level (the default); ``batch`` -- every test of that kind across the whole run.
    Raw p-values are kept; adjusted ones go in ``*_adj`` columns and drive the stars,
    binned by `star_cutoffs` (see `morphometrics_stats.star_cutoffs`; default standard).
    `min_triangles` / `min_area` (statistics block) drop small surfaces in every analysis
    that does not set its own.
    """
    if correction_family not in ("analysis", "batch"):
        raise ValueError("correction_family must be 'analysis' or 'batch'")
    from matplotlib.colors import to_rgba

    from .morphometrics_stats import apply_correction

    group = comparison.get("group", "condition")
    conds_cfg = [c for c in comparison["_conditions"]
                 if conditions is None or c["name"] in conditions]
    run_names = [c["name"] for c in conds_cfg]
    run_reference = comparison.get("reference")
    if run_reference not in run_names:
        run_reference = None
    unit_word = "organelle" if split_components else "tomogram"
    run = _Run(
        ds=ds, comparison=comparison, group=group, output_dir=output_dir,
        conditions=conditions, split_components=split_components, reps=reps, seed=seed,
        plots=plots, base_filters=base_filters, correction=correction,
        correction_family=correction_family, log=log, star_cutoffs=star_cutoffs,
        unit_word=unit_word, violins=[], unit_rows=[],
        min_triangles=min_triangles, min_area=min_area,
        names=run_names, shorts=[c["short"] for c in conds_cfg],
        # The plotting helpers index colors as sequences (color[:3]), so hand them RGBA.
        colors=[list(to_rgba(c["color"], alpha=0.9)) for c in conds_cfg],
        colors_light=[list(to_rgba(c["color"], alpha=0.3)) for c in conds_cfg],
        reference=run_reference)

    os.makedirs(output_dir, exist_ok=True)
    if run_names:
        log(f"Comparing {len(run_names)} condition(s) of '{group}': {', '.join(run_names)}")
    log(f"Unit of replication: {unit_word}"
        + (" (condition permuted at the tomogram level)" if split_components and run_names
           else " (one point per connected component)" if split_components else ""))
    log(f"Multiple-comparison correction: {correction}, within each "
        + ("analysis" if correction_family == "analysis" else "whole batch (per test)"))

    summary_rows, test_rows = [], []
    for analysis in analyses:
        if only and analysis["name"] not in only:
            continue
        plan = resolve_subsets(analysis)
        if plan.kind == "paired":
            cond = plan.subsets[0]["condition"]
            if conditions and cond not in conditions:
                continue   # --conditions restricts paired analyses to those conditions
            s_rows, t_rows = _run_paired_analysis(run, analysis, plan)
        else:
            s_rows, t_rows = _run_condition_analysis(run, analysis, plan)
        summary_rows.extend(s_rows)
        test_rows.extend(t_rows)

    if correction_family == "batch":
        # One family per level (condition vs paired-class tests are different questions).
        levels = []
        for r in test_rows:
            if r["level"] not in levels:
                levels.append(r["level"])
        for level in levels:
            rows = [r for r in test_rows if r["level"] == level]
            apply_correction(rows, correction, pcols=_PCOLS, cutoffs=star_cutoffs)
            log(f"\nAdjusted by {correction} across the batch: {len(rows)} {level} "
                "comparisons (see the *_adj columns in tests.csv).")

    _draw_violins(run.violins)

    summary = pd.DataFrame(summary_rows)
    tests = pd.DataFrame(test_rows)
    summary.to_csv(os.path.join(output_dir, "summary.csv"), index=False)
    tests_path = os.path.join(output_dir, "tests.csv")
    if test_rows:
        tests.to_csv(tests_path, index=False)
    elif os.path.exists(tests_path):
        os.remove(tests_path)          # a stale table from an earlier run would mislead
    pd.DataFrame(run.unit_rows).to_csv(os.path.join(output_dir, "units.csv"), index=False)
    ran = [a for a in analyses if not only or a["name"] in only]
    write_report(os.path.join(output_dir, "report.txt"), ran, summary_rows, test_rows,
                 correction, correction_family, star_cutoffs=star_cutoffs,
                 title=report_title)
    log(f"\nWrote {output_dir.rstrip('/')}/report.txt, summary.csv, units.csv"
        + (" and tests.csv" if test_rows else " (no tests were run)"))
    return summary, tests


def _missing_group_message(ds, group):
    """Why a comparison group is missing, and what to type instead."""
    from .config_utils import did_you_mean
    from .multidataset import _available_groups
    defined = [g for g in _available_groups(ds)]
    if not defined:
        return (f"no group `{group}` is defined: the config has no `groups:` block. Add one "
                "that assigns each tomogram to a condition, e.g.\n"
                "  groups:\n    condition:\n      Control: [\"ctrl_*\"]\n"
                "      Treated: [\"drug_*\"]\n(see docs/dataset.md, \"Grouping\").")
    return (f"no group `{group}` is defined for these tomograms. Defined groups: "
            f"{', '.join(defined)}.{did_you_mean(group, defined)} Set `comparison.group` "
            "to the one to compare (it defaults to `condition`).")


class Study:
    """A validated study, ready to run: the data, the comparison and its analyses.

    Built by `prepare_study`; `run()` hands it to `run_batch`. `compare`, `violin` and
    `compare_batch` all build one, so every command checks a config the same way.
    """

    def __init__(self, **kw):
        self.__dict__.update(kw)

    def run(self, split_components=False, plots=True, log=print, variograms=True):
        """Run the analyses, then (unless `variograms=False`) the `variograms:` block.

        When --only names variograms but no analysis, the analyses are not rerun, so an
        earlier run's tables are left as they were."""
        result = None
        if not self.only or any(a["name"] in self.only for a in self.analyses):
            result = run_batch(
                self.ds, self.comparison, self.analyses, self.output_dir, only=self.only,
                conditions=self.conditions, split_components=split_components,
                reps=self.reps, seed=self.seed, plots=plots,
                base_filters=self.base_filters, correction=self.correction,
                correction_family=self.correction_family, log=log,
                star_cutoffs=self.star_cutoffs, min_triangles=self.min_triangles,
                min_area=self.min_area, report_title=self.report_title)
        if variograms and self.config.get("variograms"):
            from .feature_variogram import run_variogram_block
            run_variogram_block(self.config, self.ds, self.output_dir, only=self.only,
                                plots=plots, log=log)
        return result


def prepare_study(config, configfile, only=(), conditions=(), reps=None, seed=None,
                  correction=None, correction_family=None, output=None, ds=None,
                  verbose=True, require_group=True, report_title="compare_batch report"):
    """Validate a study config and load its data; return a `Study`, or raise ValueError.

    Checks, in order: misspelled settings, regions, the analyses' fields, the data
    (loaded here unless `ds` is given), the comparison group and its conditions,
    `within` groups, per-analysis reference / pairs / conditions, tests and stars,
    the correction, and finally that every region and analysis finds data. The keyword
    arguments are the command-line overrides of the config's `comparison:` settings;
    `require_group=False` lets a study whose analyses name no condition (e.g. `violin`'s
    class comparison) run on data without groups.
    """
    from .multidataset import _group_buckets, load_for_analysis
    from .morphometrics_stats import CORRECTIONS

    comparison = dict(config.get("comparison") or {})
    analyses = config.get("analyses") or []
    regions = config.get("regions")
    from .feature_variogram import check_variograms, variogram_job
    problems = check_settings(comparison, analyses, config.get("statistics"), regions)
    problems += check_variograms(config.get("variograms"), regions)
    if problems:
        raise ValueError("\n  ".join(["fix these settings first:"] + problems))
    analyses = expand_regions(analyses, regions)
    validate_analyses(analyses)
    variogram_names = [variogram_job(v, regions)["name"]
                       for v in config.get("variograms") or []]
    if only:
        unknown = sorted(set(only) - {a["name"] for a in analyses} - set(variogram_names))
        if unknown:
            raise ValueError(f"--only: no analyses named {unknown}")
    if not config.get("datasets"):
        from .config_utils import require_keys
        require_keys(config, ("seg_dir", "work_dir", "segmentation_values"), configfile)

    if ds is None:
        if verbose:
            print(f"Loading data for {configfile}")
        ds = load_for_analysis(config, configfile, verbose=verbose)

    group = comparison.setdefault("group", "condition")
    buckets = _group_buckets(ds, group)
    if not buckets and require_group:
        raise ValueError(_missing_group_message(ds, group))
    comparison["_conditions"] = parse_conditions(comparison, buckets)
    unknown = [c["name"] for c in comparison["_conditions"] if c["name"] not in buckets]
    if unknown:
        raise ValueError(
            f"comparison.conditions {unknown} are not buckets of group '{group}' "
            f"(buckets: {buckets}).")
    names = {c["name"] for c in comparison["_conditions"]}
    for pair in comparison.get("pairs") or []:
        if len(pair) != 2 or any(p not in names for p in pair):
            raise ValueError(
                f"comparison.pairs entry {pair} must name two of the conditions {sorted(names)}")
    within_groups = {comparison.get("within")} | {a.get("within") for a in analyses}
    for wg in sorted(w for w in within_groups if w):
        if wg == group:
            raise ValueError(
                f"within: `{wg}` is the group being compared; `within` names another group "
                "(e.g. morphology) whose levels the comparison is made inside.")
        if not _group_buckets(ds, wg):
            raise ValueError("within: " + _missing_group_message(ds, wg))
    for a in analyses:
        if a.get("within") and resolve_subsets(a).kind == "paired":
            raise ValueError(
                f"analysis {a['name']!r}: `within` does not apply to a paired (class / "
                "region) comparison, which already looks inside one condition. Use "
                "`condition:` to choose it.")
        if resolve_subsets(a).kind == "conditions":
            if a.get("reference") is not None and a["reference"] not in names:
                raise ValueError(
                    f"analysis {a['name']!r}: reference {a['reference']!r} is not one of "
                    f"the conditions {sorted(names)}")
            for pair in a.get("pairs") or []:
                if not isinstance(pair, (list, tuple)) or len(pair) != 2 \
                        or any(p not in names for p in pair):
                    raise ValueError(
                        f"analysis {a['name']!r}: pairs entry {pair} must name two of the "
                        f"conditions {sorted(names)}")
        for sub in resolve_subsets(a).subsets:
            if sub["condition"] is not None and sub["condition"] not in buckets:
                raise ValueError(
                    f"analysis {a['name']!r}, subset {sub['name']!r}: condition "
                    f"{sub['condition']!r} is not a bucket of group '{group}' "
                    f"(buckets: {buckets}).")
        if a.get("compare") == "classes" and a.get("condition") is not None \
                and a["condition"] not in buckets:
            raise ValueError(
                f"analysis {a['name']!r}: condition {a['condition']!r} is not a bucket of "
                f"group '{group}' (buckets: {buckets}).")
    if conditions:
        bad = sorted(set(conditions) - {c["name"] for c in comparison["_conditions"]})
        if bad:
            raise ValueError(f"--conditions: unknown condition(s) {bad}")

    if comparison.get("stars", "none") not in STARS:
        raise ValueError(f"comparison.stars must be one of {STARS}")
    if comparison.get("distribution_statistic", "ks") not in DISTRIBUTION_STATISTICS:
        raise ValueError("comparison.distribution_statistic must be one of "
                         f"{', '.join(DISTRIBUTION_STATISTICS)}")
    for a in analyses:
        selected_tests(a, comparison)
        msg = check_stars_against_tests(a, comparison)
        if msg:
            raise ValueError(msg)
    corr = correction or comparison.get("correction", "holm")
    fam = correction_family or comparison.get("correction_family", "analysis")
    if corr not in CORRECTIONS:
        raise ValueError(f"comparison.correction must be one of {CORRECTIONS}")
    if fam not in ("analysis", "batch"):
        raise ValueError("comparison.correction_family must be analysis or batch")

    stats_cfg = config.get("statistics", {}) or {}
    if not isinstance(stats_cfg, dict):
        stats_cfg = {}
    base_filters = stats_cfg.get("filters", [])
    wanted = [a for a in analyses if not only or a["name"] in only]
    problems = check_regions_against_data(ds, regions, base_filters)
    if problems:
        raise ValueError("\n  ".join(["these regions would find no data:"] + problems))
    problems = check_against_data(ds, wanted, base_filters)
    if problems:
        raise ValueError("\n  ".join(["these analyses would find no data:"] + problems))
    config_dir = os.path.dirname(os.path.abspath(configfile))
    out_dir = output or os.path.join(config_dir, comparison.get("output") or "compare_batch")
    return Study(config=config, configfile=configfile, ds=ds, comparison=comparison,
                 analyses=analyses, regions=regions, base_filters=base_filters,
                 only=set(only) or None, conditions=list(conditions) or None,
                 reps=reps if reps is not None else comparison.get("reps", 5000),
                 seed=seed if seed is not None else comparison.get("seed", 0),
                 correction=corr, correction_family=fam,
                 star_cutoffs=stats_cfg.get("star_cutoffs"), output_dir=out_dir,
                 min_triangles=stats_cfg.get("min_triangles", 0) or 0,
                 min_area=stats_cfg.get("min_area", 0.0) or 0.0, report_title=report_title)


@click.command(name="compare_batch")
@click.argument("configfile", type=click.Path(exists=True))
@click.option("--only", multiple=True,
              help="Run only these analyses or variograms (by `name`; repeatable).")
@click.option("--conditions", multiple=True,
              help="Restrict to these conditions (repeatable) -- e.g. turn a 5-way "
                   "comparison into a 3-way without editing the config.")
@click.option("--split-components", is_flag=True, default=False,
              help="One unit per organelle instead of per tomogram; the condition is "
                   "then permuted at the tomogram level (nested).")
@click.option("--reps", type=int, default=None,
              help="Permutation replicates (default: comparison.reps, else 5000).")
@click.option("--seed", type=int, default=None,
              help="Permutation RNG seed (default: comparison.seed, else 0).")
@click.option("--output", default=None,
              help="Output directory (default: comparison.output, else "
                   "<config dir>/compare_batch/).")
@click.option("--correction", type=click.Choice(["holm", "fdr_bh", "bonferroni", "none"]),
              default=None,
              help="Multiple-comparison correction (default: comparison.correction, "
                   "else holm).")
@click.option("--correction-family", type=click.Choice(["analysis", "batch"]), default=None,
              help="Which tests are corrected together: the pairs within each analysis, "
                   "or every test in the run (default: comparison.correction_family, "
                   "else analysis).")
@click.option("--no-plots", is_flag=True, default=False,
              help="Write only the CSV tables, no violin/histogram figures.")
@click.option("--no-variograms", is_flag=True, default=False,
              help="Skip the config's `variograms:` block.")
def compare_batch_cli(configfile, only, conditions, split_components, reps, seed, output,
                      correction, correction_family, no_plots, no_variograms):
    """Run every analysis in the config's `analyses:` list across its conditions.

    CONFIGFILE: a config with `comparison:` and `analyses:` blocks, plus either a
    `datasets:` block (several runs) or the usual seg_dir/work_dir + `groups:` (one run).
    """
    config = load_config(configfile)
    try:
        study = prepare_study(config, configfile, only=only, conditions=conditions,
                              reps=reps, seed=seed, correction=correction,
                              correction_family=correction_family, output=output)
    except ValueError as exc:
        raise click.ClickException(str(exc))
    try:
        study.run(split_components=split_components, plots=not no_plots,
                  variograms=not no_variograms)
    except (FileNotFoundError, ImportError) as exc:
        raise click.ClickException(str(exc))


# ---------------------------------------------------------------------------
# Plain-language report
# ---------------------------------------------------------------------------

# Summary-level tests in the order the log and report mention them, with their names.
_SUMMARY_TEST_NAMES = (("mwu_p", "Mann-Whitney"), ("ttest_p", "Welch t-test"),
                       ("ks_p", "KS"), ("wilcoxon_p", "Wilcoxon signed-rank"),
                       ("ttest_rel_p", "paired t-test"))


def _log_tests(row, correction):
    """', Mann-Whitney p=0.03 (holm-adj 0.06)' for the first summary test the row has."""
    for pcol, label in _SUMMARY_TEST_NAMES:
        if pcol in row:
            adj = (f" ({correction}-adj {row[pcol + '_adj']:.3g})"
                   if pcol + "_adj" in row else "")
            return f", {label} p={row[pcol]:.3g}{adj}"
    return ""


def _report_tests(row, correction, cutoffs=None):
    """Report phrases for the summary tests this row carries.

    With the default (every test), only the primary one is shown (Mann-Whitney, or
    Wilcoxon when paired), as before; when `tests` chose others, each chosen one is shown.
    """
    present = [(pcol, label) for pcol, label in _SUMMARY_TEST_NAMES if pcol in row]
    if {"mwu_p", "ttest_p", "ks_p"} <= set(row) or {"wilcoxon_p", "ttest_rel_p"} <= set(row):
        present = present[:1]
    return [f"{label} " + _p_phrase(row, pcol, correction, cutoffs=cutoffs)
            for pcol, label in present]


def _p_phrase(row, pcol, correction, exact=False, cutoffs=None):
    """'p = 0.029 (exact; Holm-adjusted over 4) *' / 'p = 0.029 (not adjusted)'."""
    raw, adj = row.get(pcol), row.get(pcol + "_adj")
    p = adj if adj is not None and adj == adj else raw
    if p is None or p != p:
        return "p undefined (too few tomograms, or identical values)"
    how = ("not adjusted" if correction == "none" or adj is None
           else f"{_CORRECTION_NAMES.get(correction, correction)}-adjusted over "
                f"{row.get('n_comparisons', '?')}")
    stars = _star(p, cutoffs)
    return (f"p = {p:.3g} ({'exact; ' if exact else ''}{how})"
            + (f" {stars}" if stars else ""))


_CORRECTION_NAMES = {"holm": "Holm", "fdr_bh": "Benjamini-Hochberg",
                     "bonferroni": "Bonferroni"}


def _dist_phrase(row, feature):
    """'KS = 0.34' or 'Wasserstein = 2.31 (in IMM_dist units)' for a pooled-level row."""
    w = row.get("wasserstein")
    if w is not None and w == w:
        return f"Wasserstein = {w:.3g} (in {feature} units)"
    return f"KS = {row['ks']:.2f}"


def _star(p, cutoffs=None):
    from .morphometrics_stats import significance_stars
    return significance_stars(p, ns="", na="", cutoffs=cutoffs)


def _alpha(star_cutoffs):
    """The significance threshold the report speaks of: the first star cutoff."""
    from .morphometrics_stats import star_cutoffs as _cutoffs
    return _cutoffs(star_cutoffs)[0]


def _mwu_floor_note(n_a, n_b, star_cutoffs):
    """Why a Mann-Whitney test cannot reach significance with these group sizes.

    The smallest exact two-sided p for n_a vs n_b values is 2 / C(n_a + n_b, n_a) (every
    value of one group above every value of the other). Returns None when it can.
    """
    from math import comb
    if n_a < 1 or n_b < 1:
        return None
    alpha = _alpha(star_cutoffs)
    floor = min(1.0, 2.0 / comb(n_a + n_b, n_a))
    if floor < alpha:
        return None
    return (f"      With {n_a} vs {n_b} tomograms, the smallest possible Mann-Whitney p "
            f"is {floor:.3g}, so this test cannot reach p < {alpha:g}.")


def _floor_note(row, n_a, n_b, paired=False, star_cutoffs=None):
    """Say when a p-value cannot go lower with this many tomograms, and what that means."""
    if not row.get("at_floor"):
        return None
    design = (f"{n_a} tomograms with both subsets" if paired
              else f"{n_a} vs {n_b} tomograms")
    note = (f"      Before correction, p = {row['p_permutation']:.3g} is the smallest "
            f"possible with {design}: every tomogram agrees, and only more tomograms can "
            "give a smaller p.")
    adj = row.get("p_permutation_adj")
    alpha = _alpha(star_cutoffs)
    if adj is not None and adj == adj and adj >= alpha:
        note += (f"\n      After correction it cannot reach p < {alpha:g} even with a "
                 "perfectly consistent difference.")
    return note


def write_report(path, analyses, summary_rows, test_rows, correction, correction_family,
                 star_cutoffs=None, title="compare_batch report"):
    """Write report.txt: one short paragraph per comparison, in words.

    Every number comes from summary.csv / tests.csv (already corrected); the report only
    says what they mean, which way the difference goes, and the main caveat.
    """
    from .morphometrics_stats import describe_star_cutoffs
    family = "each analysis" if correction_family == "analysis" else "the whole run"
    lines = [
        title,
        "",
        "Each comparison is tested two ways:",
        "  * per-tomogram summaries: one value per tomogram (the dots on the violin);",
        "  * whole distributions: every triangle, with a p-value from shuffling whole",
        "    tomograms, so the tomogram stays the unit of replication.",
        ("p-values are not adjusted for multiple comparisons."
         if correction == "none" else
         f"p-values are adjusted for multiple comparisons "
         f"({_CORRECTION_NAMES.get(correction, correction)}, within {family})."),
        f"Stars: {describe_star_cutoffs(star_cutoffs)}.",
        "Every number below is also in summary.csv and tests.csv.",
    ]
    by_name = {a["name"]: a for a in analyses}
    order = list(dict.fromkeys(r["analysis"] for r in summary_rows + test_rows))
    for name in order:
        a = by_name.get(name, {"name": name})
        stat = a.get("statistic", DEFAULT_STATISTIC)
        rows = [r for r in test_rows if r["analysis"] == name]
        filt = ", ".join(a.get("filters") or [])
        lines += [""]
        try:
            plan = resolve_subsets(a) if "feature" in a else SubsetPlan("conditions", [])
        except ValueError:
            plan = SubsetPlan("conditions", [])
        if plan.kind == "paired":
            paired_a = is_paired(a, plan)
            where = plan.subsets[0]["condition"] or "all tomograms"
            classes = {x["class"] for x in plan.subsets}
            one_class = len(classes) == 1
            parts = []
            for sub_ in plan.subsets:
                bits = [] if one_class or sub_["name"] == sub_["class"] else [sub_["class"]]
                if sub_["filters"]:
                    # With one class, drop its now-redundant `IMM:` scope from each filter.
                    shown_f = [f.split(":", 1)[1] if one_class and f.startswith(
                        sub_["class"] + ":") else f for f in sub_["filters"]]
                    bits.append(", ".join(shown_f))
                parts.append(sub_["name"] + (f" ({'; '.join(bits)})" if bits else ""))
            on = f" on {next(iter(classes))}" if one_class else ""
            if not paired_a:
                unpaired = [r for r in rows if r["level"] != "pooled_distribution_permutation"]
                unit = ("organelle" if any(r["level"] == "per_organelle_summary"
                                           for r in unpaired) else "tomogram")
                lines.append(f"{name}: {a.get('feature')}{on}, {' vs '.join(parts)} in "
                             f"{where}, unpaired (paired: false) -- per-{unit} {stat}")
                pooled = {frozenset((r["subset_a"], r["subset_b"])): r for r in rows
                          if r["level"] == "pooled_distribution_permutation"}
                for r in unpaired:
                    ma, mb = r["mean_a"], r["mean_b"]
                    direction = (f"{r['subset_a']} higher" if ma > mb else
                                 f"{r['subset_b']} higher" if mb > ma else "no difference")
                    lines.append(f"  {r['subset_a']} vs {r['subset_b']}: {ma:.4g} vs "
                                 f"{mb:.4g} ({direction}; {int(r['n_a'])} vs {int(r['n_b'])} "
                                 f"{unit}s, treated as independent)")
                    for phrase in _report_tests(r, correction, star_cutoffs):
                        lines.append(f"    Per-{unit} {stat}s: {phrase}")
                    pr = pooled.get(frozenset((r["subset_a"], r["subset_b"])))
                    if pr is not None:
                        lines.append(f"    Whole distributions: "
                                     f"{_dist_phrase(pr, a.get('feature'))}, "
                                     + _p_phrase(pr, "p_permutation", correction,
                                                 exact=bool(pr.get("exact")),
                                                 cutoffs=star_cutoffs))
                for srow in summary_rows:
                    if srow.get("analysis") == name and srow.get("icc") is not None:
                        icc, deff = srow["icc"], srow["design_effect"]
                        if icc == icc:
                            lines.append(
                                f"  {srow['subset']}: {srow['n_organelles']} organelles in "
                                f"{srow['n_tomograms']} tomograms, ICC = {icc:.2f}"
                                + (f"; effectively about {srow['n_effective']:.0f} "
                                   "independent organelles, so the tests above overstate "
                                   "significance" if _clustered(icc, deff) else ""))
                continue
            lines.append(f"{name}: {a.get('feature')}{on}, {' vs '.join(parts)} in {where}, "
                         f"paired by tomogram -- per-tomogram {stat}")
            pooled = {frozenset((r["subset_a"], r["subset_b"])): r for r in rows
                      if r["level"] == "pooled_distribution_paired_permutation"}
            n_paired_tests = sum(1 for r in rows if r["level"] == "per_tomogram_paired_summary")
            for r in rows:
                if r["level"] != "per_tomogram_paired_summary":
                    continue
                d = r["mean_diff"]
                direction = (f"{r['subset_a']} higher" if d > 0 else
                             f"{r['subset_b']} higher" if d < 0 else "no difference")
                lines.append(f"  {r['subset_a']} vs {r['subset_b']}: {r['mean_a']:.4g} vs "
                             f"{r['mean_b']:.4g} ({direction}; {r['n_pairs']} tomograms "
                             "with both)")
                left = [f"{r[f'n_only_{t}']} with only {r[f'subset_{t}']}"
                        for t in ("a", "b") if r.get(f"n_only_{t}")]
                if left:
                    lines.append(f"    Left out (no pair): {'; '.join(left)}.")
                for phrase in _report_tests(r, correction, star_cutoffs):
                    lines.append(f"    Per-tomogram {stat}s, paired: {phrase}")
                note = _wilcoxon_floor_note(r, n_paired_tests, correction, star_cutoffs)
                if note and "wilcoxon_p" in r:
                    lines.append(f"      Note: {note[0].upper()}{note[1:]}")
                pr = pooled.get(frozenset((r["subset_a"], r["subset_b"])))
                if pr is not None:
                    ci = (f"; {pr['ci_statistic']} difference {pr['diff']:.4g} "
                          f"[{pr['diff_ci_low']:.4g}, {pr['diff_ci_high']:.4g}]"
                          if pr.get("diff") == pr.get("diff") and "diff" in pr else "")
                    lines.append(f"    Whole distributions, paired: "
                                 f"{_dist_phrase(pr, a.get('feature'))}, "
                                 + _p_phrase(pr, "p_permutation", correction,
                                             exact=bool(pr.get("exact")),
                                             cutoffs=star_cutoffs) + ci)
                    note = _floor_note(pr, pr["n_pairs"], None, paired=True,
                                       star_cutoffs=star_cutoffs)
                    if note:
                        lines.append(note)
        else:
            shown = {}
            cls, ffilt = a.get("class"), filt
            if plan.kind == "unpaired":
                shown = {x["condition"]: x["name"] for x in plan.subsets}
                cls = plan.subsets[0]["class"]
                ffilt = ", ".join(plan.subsets[0]["filters"])
            lines.append(f"{name}: {a.get('feature')} on {cls}"
                         + (f" [{ffilt}]" if ffilt else "") + f" -- per-tomogram {stat}")
            def _within(r):
                w = r.get("within")
                return w if isinstance(w, str) else None
            pooled = {(_within(r), frozenset((r["condition_a"], r["condition_b"]))): r
                      for r in rows if r["level"] == "pooled_distribution_permutation"}
            seen, last_within = set(), None
            for r in rows:
                if r["level"] == "pooled_distribution_permutation":
                    continue
                pair = (_within(r), frozenset((r["condition_a"], r["condition_b"])))
                seen.add(pair)
                if _within(r) and _within(r) != last_within:
                    g, lvl = _within(r).split("=", 1)
                    lines.append(f"  Within {g} = {lvl}:")
                    last_within = _within(r)
                start = len(lines)
                ma, mb = r["mean_a"], r["mean_b"]
                direction = (f"{r['condition_a']} higher" if ma > mb else
                             f"{r['condition_b']} higher" if mb > ma else "no difference")
                ca, cb = (shown.get(r["condition_a"], r["condition_a"]),
                          shown.get(r["condition_b"], r["condition_b"]))
                direction = (f"{ca} higher" if ma > mb else
                             f"{cb} higher" if mb > ma else "no difference")
                lines.append(f"  {ca} vs {cb}: {ma:.4g} vs {mb:.4g} ({direction}; "
                             f"{int(r['n_a'])} vs {int(r['n_b'])} tomograms)")
                for phrase in _report_tests(r, correction, star_cutoffs):
                    lines.append(f"    Per-tomogram {stat}s: {phrase}")
                if "mwu_p" in r:
                    note = _mwu_floor_note(int(r["n_a"]), int(r["n_b"]), star_cutoffs)
                    if note:
                        lines.append(note)
                pr = pooled.get(pair)
                if pr is not None:
                    lines.append(f"    Whole distributions: {_dist_phrase(pr, a.get('feature'))}, "
                                 + _p_phrase(pr, "p_permutation", correction,
                                             exact=bool(pr.get("exact")),
                                             cutoffs=star_cutoffs))
                    note = _floor_note(pr, int(pr["n_tomograms_a"]), int(pr["n_tomograms_b"]),
                                       star_cutoffs=star_cutoffs)
                    if note:
                        lines.append(note)
                if _within(r):
                    lines[start:] = ["  " + line for line in lines[start:]]
            if stat == "std" and not any(r["level"] == "pooled_distribution_permutation"
                                         for r in rows):
                lines.append("  (A spread analysis: compared on per-tomogram values only.)")
    with open(path, "w") as handle:
        handle.write("\n".join(lines) + "\n")
    return path


if __name__ == "__main__":
    compare_batch_cli()
