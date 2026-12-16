"""Which surface files belong to which tomogram.

Surfaces are named ``<segmentation>_<label>.AVV_rh<radius_hit>.gt`` (plus ``.vtp`` /
``.csv``), where ``<segmentation>`` is the segmentation's file name without ``.mrc``
and ``<label>`` is a key of ``segmentation_values``. A segmentation belongs to the
tomogram whose name is the LONGEST prefix of the segmentation's name, so ``TS_1.mrc``
owns ``TS_1_labels_OMM...`` but not ``TS_10_OMM...`` when ``TS_10.mrc`` also exists
(``validate`` reports the same pairing).
"""

import os
from glob import glob


def split_surface(path, labels):
    """``(segmentation, label)`` for a surface file name, or None when the name does not
    end in ``_<label>`` for one of `labels` (e.g. ``_refined_iter2`` intermediates)."""
    stem = os.path.basename(path).split(".AVV_rh")[0].split(".surface")[0]
    for label in sorted(labels, key=len, reverse=True):
        suffix = f"_{label}"
        if stem.endswith(suffix) and len(stem) > len(suffix):
            return stem[:-len(suffix)], label
    return None


def tomogram_for(segmentation, tomo_bases):
    """The tomogram name (from `tomo_bases`) that owns `segmentation`: the longest one
    that is a prefix of it, or None."""
    matches = [t for t in tomo_bases if segmentation.startswith(t)]
    return max(matches, key=len) if matches else None


def tomo_bases_in(tomo_dir):
    """Tomogram names (file names without ``.mrc``) in `tomo_dir`, sorted."""
    return [os.path.basename(p)[:-4] for p in sorted(glob(os.path.join(tomo_dir, "*.mrc")))]


def segmentations_in(seg_dir):
    """Sorted paths of the ``.mrc`` segmentations in `seg_dir`."""
    return sorted(glob(os.path.join(seg_dir, "*.mrc")))


def graphs_for_tomogram(work_dir, tomo_base, tomo_bases, labels, radius_hit=None,
                        label=None):
    """Sorted ``.gt`` graphs in `work_dir` that belong to tomogram `tomo_base`.

    Keeps only canonical surfaces (``<segmentation>_<label>.AVV_rh<r>.gt`` for a
    configured label, optionally just `label`) whose segmentation belongs to this
    tomogram rather than to another one whose name it also starts with.
    """
    rh = "*" if radius_hit is None else radius_hit
    tomo_bases = set(tomo_bases) | {tomo_base}
    out = []
    for path in glob(os.path.join(work_dir, f"{tomo_base}*.AVV_rh{rh}.gt")):
        parts = split_surface(path, labels)
        if parts is None or (label is not None and parts[1] != label):
            continue
        if tomogram_for(parts[0], tomo_bases) == tomo_base:
            out.append(path)
    return sorted(out)
