#! /usr/bin/env python
"""A lazy, metadata-aware index of a morphometrics run's per-surface tables.

`Dataset` is the successor to `morphometrics_stats.Experiment`. It shares the useful
access pattern -- `dataset[tomogram][class]` gives a surface's per-triangle dataframe --
but sheds the parts that made `Experiment` painful:

- **Lazy.** Building the index only globs filenames; a surface's CSV is read (and cached)
  the first time it is accessed, so assembling a dataset over a large run is cheap.
- **Config-driven grouping instead of hardcoded lists.** A `groups:` config block maps
  tomograms to metadata (condition, morphology, ...) by name or glob pattern, replacing
  the `conditions = [...]` lists and `key[1] == "F"` filename hacks in the research
  scripts. Assignment is validated at load: every included tomogram must land in exactly
  one bucket per group, or a clear error is raised.
- **Metadata-aware selection.** `dataset.surfaces(label="IMM", condition="Tg")` iterates
  the surfaces matching a class and/or any group values, so a treatment comparison flows
  from the grouping rather than from re-deriving membership per script.

Grouping (metadata) is orthogonal to selection (which tomograms exist at all): the latter
reuses the phase-2 `statistics.include_tomograms` / `exclude_tomograms` config keys via
`surface_selection`.

Example config::

    groups:
      condition:
        Tg:      ["TF*", "UF*"]
        Vehicle: ["TE*", "UE*"]
      morphology:
        fragmented: ["?F*"]
        elongated:  ["?E*"]
    statistics:
      exclude_tomograms: ["UF3", "TE1"]
"""

__author__ = "Benjamin Barad"
__email__ = "benjamin.barad@gmail.com"
__license__ = "GPLv3"

import hashlib
import os
from glob import glob

import numpy as np
import pandas as pd

from .surface_selection import _matches_any, select_tomograms


def read_surface_csv(path, columns=None):
    """Read a per-triangle surface CSV, optionally only `columns` (which must exist).

    Uses pandas' pyarrow engine when pyarrow is installed: it is multithreaded and ~9x
    faster than the default parser on surface tables (identical columns, dtypes and
    missing values; floats can differ in the last digit, since pyarrow rounds correctly).
    Falls back to the default parser if pyarrow is missing or cannot read the file.
    """
    from importlib.util import find_spec
    if find_spec("pyarrow") is None:
        return pd.read_csv(path, usecols=columns)
    try:
        return pd.read_csv(path, usecols=columns, engine="pyarrow")
    except (FileNotFoundError, PermissionError):
        raise
    except Exception:
        return pd.read_csv(path, usecols=columns)


def _surface_cache_key(path):
    """A short content-independent key for a source CSV: its path, mtime, and size.

    Cheap (a single stat, no file read) and sufficient to detect that a surface has been
    re-run: any edit changes the mtime and usually the size, so the key changes and the
    stale parquet is bypassed.
    """
    st = os.stat(path)
    raw = f"{os.path.abspath(path)}|{st.st_mtime_ns}|{st.st_size}"
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


REST = "rest"


def _bucket_patterns(group_name, label, spec):
    """Normalize one bucket's spec to a list of glob patterns, or the REST marker.

    A bucket is a list of names/globs, a single name/glob string, or the reserved word
    ``rest`` ("every tomogram no other bucket in this group claimed"). An empty or null
    spec is rejected: read literally it matches nothing, which is never what a bucket is
    for, and silently treating it as a catch-all would sweep in every leftover tomogram.
    Use ``"*"`` for "every tomogram". (To use a tomogram literally named ``rest``, put it
    in a list: ``[rest]``.)
    """
    if isinstance(spec, str):
        if spec == REST:
            return REST
        return [spec] if spec else _empty_bucket_error(group_name, label)
    if spec is None or (isinstance(spec, (list, tuple)) and len(spec) == 0):
        _empty_bucket_error(group_name, label)
    if not isinstance(spec, (list, tuple)):
        raise ValueError(f"group '{group_name}', bucket '{label}': expected a list of "
                         f"names/globs, a single glob, or `{REST}`; got {spec!r}")
    return [str(p) for p in spec]


def _empty_bucket_error(group_name, label):
    raise ValueError(
        f"group '{group_name}', bucket '{label}' is empty. Say what it holds: \"*\" for "
        f"every tomogram, `{REST}` for every tomogram no other bucket claims, or a list "
        "of names/globs.")


def _normalize_groups(groups):
    """{group: {bucket: patterns | REST}}, validated (at most one `rest` per group)."""
    out = {}
    for group_name, buckets in (groups or {}).items():
        if not isinstance(buckets, dict) or not buckets:
            raise ValueError(f"group '{group_name}' must map bucket names to patterns")
        norm = {label: _bucket_patterns(group_name, label, spec)
                for label, spec in buckets.items()}
        rests = [label for label, p in norm.items() if p == REST]
        if len(rests) > 1:
            raise ValueError(
                f"group '{group_name}' has more than one `{REST}` bucket: "
                f"{', '.join(rests)}. At most one bucket may take the remainder.")
        out[group_name] = norm
    return out


def assign_groups(tomograms, groups):
    """Map each tomogram to its bucket in every group, validating the assignment.

    `groups` is `{group_name: {bucket_label: patterns}}`, where patterns is a list of
    names/globs, a single glob (``"*"`` = every tomogram), or the reserved word ``rest``
    (the tomograms no other bucket in the group claimed -- e.g.
    `{Positive: [tomo1, tomo2], Negative: rest}`). Returns
    `{tomogram: {group_name: bucket_label}}`. Raises ValueError listing every problem if
    any tomogram matches zero buckets (unassigned) or more than one (ambiguous) in a
    group -- so a mislabeled tomogram is a load-time error, not a silent mistake.
    """
    groups = _normalize_groups(groups)
    assignment = {}
    problems = []
    for tomo in tomograms:
        meta = {}
        for group_name, buckets in groups.items():
            rest = next((label for label, p in buckets.items() if p == REST), None)
            matched = [label for label, patterns in buckets.items()
                       if patterns != REST and _matches_any(tomo, patterns)]
            if len(matched) == 1:
                meta[group_name] = matched[0]
            elif not matched and rest is not None:
                meta[group_name] = rest
            elif not matched:
                problems.append(
                    f"  {tomo}: no bucket in group '{group_name}' "
                    f"(buckets: {', '.join(buckets)})")
            else:
                problems.append(
                    f"  {tomo}: matches {len(matched)} buckets in group '{group_name}': "
                    f"{', '.join(matched)}")
        assignment[tomo] = meta
    if problems:
        raise ValueError(
            "config `groups:` does not assign every tomogram to exactly one bucket per "
            f"group. Fix the patterns, add a `{REST}` bucket, or exclude these tomograms "
            "via statistics.exclude_tomograms:\n" + "\n".join(problems))
    return assignment


def _listable(columns):
    """Columns worth showing a user: drop coordinate/vector components and raw indices."""
    skip_suffix = ("_x", "_y", "_z")
    return sorted(c for c in columns if not c.endswith(skip_suffix) and c != "index"
                  and not c.endswith("_index") and not c.startswith("self_id"))


def explain_missing(ds, feature, label, clauses=(), where=""):
    """Problems (strings) that would leave `feature` on class `label` with no data.

    Checks, against the data itself: that the class exists, that its surfaces have the
    `feature` column (skipped when `feature` is None), and that every filter applying to it names a column it has. Each
    message names what is available and the closest match, so a typo is fixed from the
    error alone. Empty list = no problem found. `ds` is a Dataset or MultiDataset.
    """
    from .config_utils import did_you_mean
    from .surface_filters import clauses_for_class

    prefix = f"{where}: " if where else ""
    if label not in ds.labels:
        return [f"{prefix}class `{label}` is not one of {', '.join(ds.labels)}."
                f"{did_you_mean(label, ds.labels)}"]
    cols = ds.columns(label)
    if not cols:
        return [f"{prefix}no surface files were found for class `{label}`."]
    problems = []
    shown = ", ".join(_listable(cols))
    if feature is not None and feature not in cols:
        problems.append(f"{prefix}no column `{feature}` on {label}."
                        f"{did_you_mean(feature, list(cols))} {label} has: {shown}")
    for c in clauses or ():
        if c["cls"] is not None and c["cls"] not in ds.labels:
            problems.append(f"{prefix}filter `{c['spec']}` names class `{c['cls']}`, which "
                            f"is not one of {', '.join(ds.labels)}."
                            f"{did_you_mean(c['cls'], ds.labels)}")
    for c in clauses_for_class(clauses or (), label):
        if c["prop"] not in cols:
            problems.append(f"{prefix}filter `{c['spec']}` uses `{c['prop']}`, which {label} "
                            f"does not have.{did_you_mean(c['prop'], list(cols))}")
    return problems


def explain_missing_anywhere(ds, feature, clauses=()):
    """Why `feature` yields no data on ANY class (for commands that span every class)."""
    from .config_utils import did_you_mean

    per_class = {lab: ds.columns(lab) for lab in ds.labels}
    every = sorted({c for cols in per_class.values() for c in cols})
    if not every:
        return "no surface files were found for any class."
    have = [lab for lab, cols in per_class.items() if feature in cols]
    if not have:
        lines = [f"no class has a `{feature}` column.{did_you_mean(feature, every)}"]
        lines += [f"  {lab}: {', '.join(_listable(cols))}"
                  for lab, cols in per_class.items() if cols]
        return "\n".join(lines)
    problems = [m for lab in have for m in explain_missing(ds, feature, lab, clauses)]
    if problems:
        return "\n".join(problems)
    return (f"`{feature}` exists on {', '.join(have)}, but no triangles survived the "
            "filters and size thresholds.")


class SurfaceView:
    """One `(tomogram, class)` surface: its path, existence, and (lazy) dataframe."""

    def __init__(self, dataset, tomo, label):
        self.dataset = dataset
        self.tomo = tomo
        self.label = label

    @property
    def path(self):
        return self.dataset.surface_path(self.tomo, self.label)

    def exists(self):
        return self.dataset.exists(self.tomo, self.label)

    def load(self):
        """The per-triangle dataframe (read once, then cached on the dataset)."""
        return self.dataset.load(self.tomo, self.label)

    @property
    def metadata(self):
        return self.dataset.metadata(self.tomo)

    def __repr__(self):
        return f"SurfaceView({self.tomo!r}, {self.label!r})"


class TomogramView:
    """Metadata plus per-class surface access for one tomogram.

    `dataset[tomo][label]` returns the class's dataframe (lazy), mirroring the old
    `Experiment[tomo][label]` access. Use `.surface(label)` for a non-loading handle.
    """

    def __init__(self, dataset, tomo):
        self.dataset = dataset
        self.tomo = tomo

    @property
    def metadata(self):
        return self.dataset.metadata(self.tomo)

    def classes(self):
        """The configured classes whose surface file exists for this tomogram."""
        return [label for label in self.dataset.labels
                if self.dataset.surface(self.tomo, label).exists()]

    def surface(self, label):
        return self.dataset.surface(self.tomo, label)

    def __getitem__(self, label):
        return self.dataset.load(self.tomo, label)

    def __contains__(self, label):
        return self.dataset.surface(self.tomo, label).exists()

    def __repr__(self):
        return f"TomogramView({self.tomo!r}, metadata={self.metadata})"


def classes_with_feature(ds, feature, clauses=(), classes=()):
    """The classes a one-feature command compares: `classes` (checked against the data,
    duplicates dropped) or else every class whose surfaces carry `feature` after
    `clauses`. Raises ValueError, saying why, when there are none."""
    if classes:
        unknown = [c for c in classes if c not in ds.labels]
        if unknown:
            raise ValueError(f"--class {unknown} not among the classes {ds.labels}")
        return list(dict.fromkeys(classes))
    used = [lab for lab in ds.labels if feature in ds.columns(lab)
            and not explain_missing(ds, feature, lab, clauses)]
    if not used:
        raise ValueError(explain_missing_anywhere(ds, feature, clauses))
    return used


def analysis_columns(feature, filters=None, label=None, *extra):
    """The columns `triangle_mask` reads for one class: the feature, `area`, the
    properties of the filters that apply to `label`, and any `extra` names."""
    from .surface_filters import clauses_for_class
    cols = [feature, "area"] + [c["prop"] for c in clauses_for_class(filters, label)]
    return list(dict.fromkeys(c for c in (*cols, *extra) if c))


def triangle_mask(df, feature, filters=None, label=None):
    """(values, areas, mask) of one surface's `feature`: the mask keeps triangles with a
    finite value and a finite, positive area that pass `filters` (parsed clauses)."""
    from .surface_filters import filter_mask
    values = df[feature].to_numpy(dtype=float)
    areas = df["area"].to_numpy(dtype=float)
    mask = np.isfinite(values) & np.isfinite(areas) & (areas > 0)
    if filters:
        mask &= filter_mask(df, filters, label)
    return values, areas, mask


class Dataset:
    """A lazy index of a morphometrics run's surfaces, with per-tomogram metadata."""

    def __init__(self, work_dir, labels, tomograms, radius_hit=9, groups=None, name=None,
                 cache_dir=None, excluded_tomograms=None):
        """Build an index. Prefer :meth:`from_config`.

        Args:
            work_dir: directory of per-surface ``*.AVV_rh{rh}.csv`` tables (trailing /).
            labels: ordered class names (from ``segmentation_values``).
            tomograms: tomogram base names that make up this dataset (already selected).
            radius_hit: pycurv radius-hit, part of the surface-file extension.
            groups: ``{group: {bucket: [patterns]}}`` metadata mapping (validated here).
            name: optional label for the dataset.
            cache_dir: directory for the persistent parquet parse-cache (created on first
                write). ``None`` disables it (in-memory caching only).
        """
        self.work_dir = work_dir
        self.labels = list(labels)
        self.tomogram_names = list(tomograms)
        self.radius_hit = radius_hit
        self.extension = f".AVV_rh{radius_hit}.csv"
        self.name = name
        self.groups = groups or {}
        self.excluded_tomograms = list(excluded_tomograms or [])
        self._metadata = assign_groups(self.tomogram_names, self.groups)
        self._cache = {}        # (tomo, label) -> dataframe of the columns read so far
        self._full = set()      # keys whose cached dataframe holds every column
        self._headers = {}      # (tomo, label) -> column names (header-only read)
        self.cache_dir = cache_dir
        self._parquet_disabled = False   # set if pyarrow is missing at runtime

    @classmethod
    def from_config(cls, config, name=None, cache=None):
        """Build a Dataset from a loaded pipeline config.

        Discovers tomograms from ``seg_dir/*.mrc``, applies the phase-2
        ``statistics.include_tomograms`` / ``exclude_tomograms`` selection, and reads the
        top-level ``groups:`` block for metadata.

        The parquet parse-cache is enabled by the ``cache`` argument, or by
        ``statistics.cache`` in the config if ``cache`` is None: ``True`` uses a default
        ``.morphometrics_cache/`` under ``work_dir``; a string is used as the cache
        directory; ``False`` disables it.
        """
        work_dir = config["work_dir"]
        radius_hit = config.get("curvature_measurements", {}).get("radius_hit", 9)
        labels = list(config["segmentation_values"].keys())
        from .surface_files import segmentations_in
        all_tomograms = [os.path.basename(f)[:-4]
                         for f in segmentations_in(config["seg_dir"])]
        from .config_utils import statistics_settings
        stats_cfg = statistics_settings(config)
        used, excluded = select_tomograms(
            all_tomograms, stats_cfg.get("include_tomograms"),
            stats_cfg.get("exclude_tomograms"))
        if cache is None:
            cache = stats_cfg.get("cache", False)
        cache_dir = cls._resolve_cache_dir(cache, work_dir)
        return cls(work_dir, labels, used, radius_hit=radius_hit,
                   groups=config.get("groups") or {}, name=name, cache_dir=cache_dir,
                   excluded_tomograms=excluded)

    @classmethod
    def from_work_dir(cls, work_dir, labels, radius_hit=9, groups=None, name=None,
                      cache=False, include_tomograms=None, exclude_tomograms=None):
        """Build a Dataset by discovering tomograms from the surface CSVs in `work_dir`.

        For runs whose segmentation folder has moved or is not at hand (e.g. older
        configs that used `data_dir`): a tomogram is any `<tomo>_<label>.AVV_rh{rh}.csv`
        prefix for one of `labels`. Otherwise identical to :meth:`from_config`.
        """
        if not work_dir.endswith("/"):
            work_dir += "/"
        extension = f".AVV_rh{radius_hit}.csv"
        found = set()
        for path in glob(work_dir + "*" + extension):
            base = os.path.basename(path)[: -len(extension)]
            for label in labels:
                if base.endswith("_" + label):
                    found.add(base[: -(len(label) + 1)])
        used, excluded = select_tomograms(sorted(found), include_tomograms,
                                          exclude_tomograms)
        return cls(work_dir, labels, used, radius_hit=radius_hit, groups=groups or {},
                   name=name, cache_dir=cls._resolve_cache_dir(cache, work_dir),
                   excluded_tomograms=excluded)

    @staticmethod
    def _resolve_cache_dir(cache, work_dir):
        """Turn a ``cache`` config value (bool / path / None) into a cache directory."""
        if not cache:
            return None
        if cache is True:
            return work_dir + ".morphometrics_cache/"
        cache = str(cache)
        return cache if cache.endswith("/") else cache + "/"

    # --- paths and lazy loading ---

    def surface_path(self, tomo, label):
        return f"{self.work_dir}{tomo}_{label}{self.extension}"

    def surface(self, tomo, label):
        return SurfaceView(self, tomo, label)

    def exists(self, tomo, label):
        """Whether a surface is available. Override with `load` for a non-CSV backend."""
        return os.path.isfile(self.surface_path(tomo, label))

    def load(self, tomo, label, columns=None):
        """Read (and cache) a surface's per-triangle dataframe.

        With `columns`, only those columns are read and kept (any the surface lacks are
        left out, so check membership as usual); the result may also hold columns read
        earlier. Without it, every column is read. Analyses that pass the few columns
        they use read faster and hold a fraction of the memory.

        In-memory-cached per process. When a `cache_dir` is set, the parsed table is also
        cached to parquet keyed by the source CSV's path/mtime/size, so a later run (or a
        later Dataset) reads parquet instead of the CSV. Editing/re-running the surface
        changes the key, so a stale cache is never used.
        """
        key = (tomo, label)
        if key in self._full:
            return self._cache[key]
        path = self.surface_path(tomo, label)
        if not os.path.isfile(path):
            raise KeyError(f"no surface file for tomogram {tomo!r}, class {label!r} "
                           f"(expected {path})")
        if columns is None:
            df = self._read_with_cache(tomo, label, path)
            self._cache[key] = df
            self._full.add(key)
            return df
        available = set(self.surface_columns(tomo, label))
        have = self._cache.get(key)
        missing = [c for c in dict.fromkeys(columns)
                   if c in available and (have is None or c not in have.columns)]
        if missing:
            new = self._read_with_cache(tomo, label, path, missing)
            have = new if have is None else pd.concat([have, new], axis=1)
            self._cache[key] = have
        if have is None:   # none of the requested columns exist on this surface
            have = pd.DataFrame(index=pd.RangeIndex(self._row_count(tomo, label, path)))
        return have

    def _row_count(self, tomo, label, path):
        """Number of triangles, from the narrowest column (for an all-missing request)."""
        first = self.surface_columns(tomo, label)[:1]
        return len(self._read_with_cache(tomo, label, path, first)) if first else 0

    def _read_with_cache(self, tomo, label, path, columns=None):
        """Read `path` (or just `columns`), through the parquet cache when configured."""
        if not self.cache_dir or self._parquet_disabled:
            return read_surface_csv(path, columns)
        cpath = f"{self.cache_dir}{tomo}_{label}-{_surface_cache_key(path)}.parquet"
        if os.path.isfile(cpath):
            try:
                return pd.read_parquet(cpath, columns=columns)
            except Exception:
                pass   # unreadable/corrupt cache -> fall through and re-parse
        df = read_surface_csv(path)   # the cache always holds the whole table
        self._write_cache(tomo, label, cpath, df)
        return df if columns is None else df[list(columns)]

    def _write_cache(self, tomo, label, cpath, df):
        """Best-effort parquet write; disable the cache (with a note) if it can't work."""
        try:
            os.makedirs(self.cache_dir, exist_ok=True)
            # A fresh source (new mtime/size) yields a new key; drop the old entry so the
            # cache directory does not accumulate one parquet per edit.
            for stale in glob(f"{self.cache_dir}{tomo}_{label}-*.parquet"):
                if stale != cpath:
                    try:
                        os.remove(stale)
                    except OSError:
                        pass
            df.to_parquet(cpath, index=False)
        except Exception as exc:
            self._parquet_disabled = True
            print(f"  NOTE: parquet caching disabled ({type(exc).__name__}: {exc}). "
                  "Install pyarrow to enable it; analysis continues from the CSVs.")

    def surface_columns(self, tomo, label):
        """Column names of one surface, from its header only (no full read)."""
        key = (tomo, label)
        if key in self._full:
            return list(self._cache[key].columns)
        if key not in self._headers:
            self._headers[key] = list(pd.read_csv(self.surface_path(tomo, label),
                                                  nrows=0).columns)
        return list(self._headers[key])

    def columns(self, label):
        """{column: number of surfaces that have it} over this class's present surfaces."""
        counts = {}
        for tomo in self.tomogram_names:
            if self.exists(tomo, label):
                for col in self.surface_columns(tomo, label):
                    counts[col] = counts.get(col, 0) + 1
        return counts

    def to_experiment(self, name=None):
        """Materialize an `morphometrics_stats.Experiment` (loads every present surface).

        A convenience bridge for the pickle-based `old_scripts/`; loses the lazy loading
        and the group metadata.
        """
        from .morphometrics_stats import Experiment, Tomogram
        exp = Experiment(name or self.name or "dataset")
        for tomo in self.tomogram_names:
            t = Tomogram(tomo, [], [])
            for label in self[tomo].classes():
                t[label] = self.load(tomo, label)
            exp[tomo] = t
        return exp

    def to_pickle(self, path, name=None):
        """Export a materialized `Experiment` pickle for continuity with older scripts.

        This is a convenience snapshot, NOT the cache: pickles of numpy-backed objects do
        not load across a numpy major-version change (the reason the cache is parquet, not
        pickle). Prefer re-building the Dataset from the config where possible.
        """
        import pickle
        with open(path, "wb") as handle:
            pickle.dump(self.to_experiment(name=name), handle)
        return path

    # --- metadata ---

    def metadata(self, tomo):
        """The group metadata dict for a tomogram (e.g. {'condition': 'Tg'})."""
        return dict(self._metadata.get(tomo, {}))

    # --- access / iteration / selection ---

    def tomograms(self):
        return list(self.tomogram_names)

    def __getitem__(self, tomo):
        if tomo not in self._metadata:
            raise KeyError(f"tomogram {tomo!r} is not in this dataset")
        return TomogramView(self, tomo)

    def __iter__(self):
        for tomo in self.tomogram_names:
            yield TomogramView(self, tomo)

    def __len__(self):
        return len(self.tomogram_names)

    def __contains__(self, tomo):
        return tomo in self._metadata

    def surfaces(self, label=None, exists_only=True, **group_values):
        """Iterate SurfaceViews matching a class and/or group-metadata values.

        `label` limits to one class (default: every configured class). Keyword args select
        by group metadata, e.g. `surfaces(label="IMM", condition="Tg")` yields the IMM
        surfaces of every Tg tomogram. With `exists_only` (default), only surfaces whose
        file is present are yielded.
        """
        wanted_labels = [label] if label is not None else self.labels
        for tomo in self.tomogram_names:
            meta = self._metadata.get(tomo, {})
            if any(meta.get(g) != v for g, v in group_values.items()):
                continue
            for lab in wanted_labels:
                view = SurfaceView(self, tomo, lab)
                if exists_only and not view.exists():
                    continue
                yield view

    def collect_feature(self, feature, split_components=False,
                        component_column="component_number", filters=None,
                        min_triangles=0, min_area=0.0):
        """Per-unit (values, areas) arrays for `feature`, with filtering and size selection.

        Returns `(records, diagnostics)`. `records` is a list of
        `(label, unit, stratum, values, areas)`: `unit` is the data point (a tomogram, or
        `tomogram#cN` when `split_components`), `stratum` is the tomogram it came from (for
        nested tests / ICC). Non-finite and zero-area triangles are dropped; `filters`
        (parsed clauses from `surface_filters`) further restrict triangles per class; a
        unit left below `min_triangles` / `min_area` is dropped and counted.

        This is the shared collection the `violin`, `compare`, permutation, and cluster-CI
        tools consume -- surfaces load through the parquet cache, and the tomogram set has
        already been narrowed by the include/exclude selection.
        """
        from .surface_selection import passes_size

        dropped_units = 0
        records = []

        def _emit(label, unit, stratum, values, areas, keep):
            nonlocal dropped_units
            if not keep.any():
                return
            if not passes_size(int(keep.sum()), float(areas[keep].sum()),
                               min_triangles, min_area):
                dropped_units += 1
                return
            records.append((label, unit, stratum, values[keep], areas[keep]))

        for label in self.labels:
            for tomo in self.tomogram_names:
                if not self.surface(tomo, label).exists():
                    continue
                df = self.load(tomo, label, columns=analysis_columns(
                    feature, filters, label,
                    component_column if split_components else None))
                if feature not in df.columns or "area" not in df.columns:
                    continue
                values, areas, finite = triangle_mask(df, feature, filters, label)
                if split_components:
                    if component_column not in df.columns:
                        continue
                    comp = df[component_column].to_numpy()
                    for cid in np.unique(comp[comp > 0]):
                        _emit(label, f"{tomo}#c{int(cid)}", tomo, values, areas,
                              finite & (comp == cid))
                else:
                    _emit(label, tomo, tomo, values, areas, finite)

        diagnostics = {"used_tomograms": list(self.tomogram_names),
                       "excluded_tomograms": list(self.excluded_tomograms),
                       "dropped_units": dropped_units}
        return records, diagnostics

    def __repr__(self):
        return (f"Dataset(name={self.name!r}, {len(self.tomogram_names)} tomogram(s), "
                f"labels={self.labels}, groups={list(self.groups)})")


# ---------------------------------------------------------------------------
# Legacy-pickle backend
# ---------------------------------------------------------------------------

class _LegacyExperimentUnpickler:
    """Unpickle an `Experiment` pickle whatever module its classes were recorded under.

    The research scripts pickled `Experiment`/`Tomogram` from a script, so the pickle
    names them as `__main__.Experiment` (or `morphometrics_stats.Experiment` when the
    module was imported bare). Rather than injecting the classes into `__main__`, this
    remaps those two names to the library classes at load time.
    """

    _NAMES = ("Experiment", "Tomogram")

    @classmethod
    def load(cls, handle):
        import pickle

        from . import morphometrics_stats

        class _Unpickler(pickle.Unpickler):
            def find_class(self, module, name):
                if name in cls._NAMES and (module == "__main__"
                                           or module.split(".")[-1] == "morphometrics_stats"):
                    return getattr(morphometrics_stats, name)
                return super().find_class(module, name)

        return _Unpickler(handle).load()


def read_experiment_pickle(path):
    """Load a legacy `morphometrics_stats.Experiment` pickle.

    A migration path, not a storage format: pickles of numpy-backed objects do not load
    across a numpy major-version change (a numpy-1.x environment cannot read a numpy-2.x
    pickle), so regenerate per-surface CSVs from these while they still load.
    """
    with open(path, "rb") as handle:
        return _LegacyExperimentUnpickler.load(handle)


class PickleDataset(Dataset):
    """A Dataset whose surfaces come from a legacy `Experiment` pickle instead of CSVs.

    The backend contract of :class:`Dataset` is `surface_path` / `exists` / `load`;
    overriding `exists` and `load` is all a backend needs, so filtering, grouping,
    selection and `collect_feature` work unchanged. Use this for datasets whose source
    CSVs no longer exist. There is no parquet cache (the whole pickle is in memory).
    """

    def __init__(self, experiment, labels=None, tomograms=None, groups=None, name=None,
                 excluded_tomograms=None, source_path=None):
        self.experiment = experiment
        self.source_path = source_path
        if labels is None:
            labels = sorted({lab for t in experiment.tomograms.values()
                             for lab in getattr(t, "dataframe_names", [])})
        if tomograms is None:
            tomograms = sorted(experiment.tomograms)
        super().__init__(work_dir="", labels=labels, tomograms=tomograms, groups=groups,
                         name=name, cache_dir=None, excluded_tomograms=excluded_tomograms)

    @classmethod
    def from_pickle(cls, path, labels=None, groups=None, name=None,
                    include_tomograms=None, exclude_tomograms=None):
        """Load `path` (see :func:`read_experiment_pickle`) and index its surfaces."""
        experiment = read_experiment_pickle(path)
        used, excluded = select_tomograms(sorted(experiment.tomograms),
                                          include_tomograms, exclude_tomograms)
        return cls(experiment, labels=labels, tomograms=used, groups=groups, name=name,
                   excluded_tomograms=excluded, source_path=path)

    def surface_path(self, tomo, label):
        return f"{self.source_path or '<pickle>'}::{tomo}/{label}"

    def exists(self, tomo, label):
        tomogram = self.experiment.tomograms.get(tomo)
        return tomogram is not None and tomogram.has_key(label)

    def load(self, tomo, label, columns=None):
        # Pickled surfaces are already in memory, so `columns` is accepted but unused.
        if not self.exists(tomo, label):
            raise KeyError(f"pickle has no surface for tomogram {tomo!r}, class {label!r}")
        return self.experiment.tomograms[tomo][label]

    def surface_columns(self, tomo, label):
        return list(self.load(tomo, label).columns)

    def to_experiment(self, name=None):
        return self.experiment

    def __repr__(self):
        return (f"PickleDataset(name={self.name!r}, {len(self.tomogram_names)} "
                f"tomogram(s), labels={self.labels}, groups={list(self.groups)})")
