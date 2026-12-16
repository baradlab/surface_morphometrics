"""One way to run per-triangle work on worker processes, used by every pool in the package.

Workers are started with ``spawn`` (a fresh interpreter), never ``fork``: forking a
process that has loaded graph-tool / OpenMP can deadlock, and macOS already defaults to
spawn, so this behaves the same on every platform. Spawn normally pickles each worker's
arguments, which for the per-triangle tables (about 1 GB on a large membrane) costs time
and a full copy per worker. Instead, large arrays are written once to a temporary file
and every worker memory-maps it read-only, so all workers share one copy in the OS file
cache.

pycurv's own worker pools and scipy's KD-tree threads are not routed through here.
"""

import os
import shutil
import tempfile
import multiprocessing as mp

import numpy as np

#: Arrays at least this large (bytes) are shared through a memory-mapped file.
SHARE_BYTES = 1 << 20


class _Shared:
    """Placeholder for an array a worker should memory-map from `path`."""

    def __init__(self, path):
        self.path = path


def _attach(initializer, args):
    """Worker-side initializer: swap each placeholder for its memory-mapped array."""
    args = tuple(np.load(a.path, mmap_mode="r") if isinstance(a, _Shared) else a
                 for a in args)
    initializer(*args)


def worker_count(cores=None):
    """`cores` (the config setting) as a usable worker count: at least 1, and the
    machine's CPU count when unset."""
    if cores is None:
        return os.cpu_count() or 1
    return max(1, int(cores))


def run_chunks(func, n_items, initializer, initargs, cores=None, min_chunk=100,
               progress=None):
    """Run ``func(list_of_indices)`` over ``range(n_items)`` on spawned workers.

    Each worker first calls ``initializer(*initargs)`` (large arrays in `initargs` are
    shared, not copied). Items are split into about four chunks per worker (at least
    `min_chunk` items each) and results come back in order, flattened: ``func`` returns
    one result per index. `progress` is an optional tqdm description.
    """
    n_workers = worker_count(cores)
    chunk = max(min_chunk, n_items // (n_workers * 4) or 1)
    chunks = [list(range(i, min(i + chunk, n_items))) for i in range(0, n_items, chunk)]
    tmp = tempfile.mkdtemp(prefix="morphometrics_shared_")
    try:
        shared = []
        for k, arg in enumerate(initargs):
            if isinstance(arg, np.ndarray) and arg.nbytes >= SHARE_BYTES:
                path = os.path.join(tmp, f"arg{k}.npy")
                np.save(path, arg)  # keeps memory layout (and so summation order)
                shared.append(_Shared(path))
            else:
                shared.append(arg)
        ctx = mp.get_context("spawn")
        with ctx.Pool(n_workers, initializer=_attach,
                      initargs=(initializer, tuple(shared))) as pool:
            results = pool.imap(func, chunks)
            if progress:
                from tqdm import tqdm
                results = tqdm(results, total=len(chunks), desc=progress)
            return [r for part in results for r in part]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
