"""run_chunks: spawned workers, shared (memory-mapped) large arrays, ordered results."""
import numpy as np

from surface_morphometrics import _thickness_worker as tw
from surface_morphometrics import parallel


def _bilayer_tables(n=40, seed=0):
    rng = np.random.default_rng(seed)
    x = np.linspace(-10, 10, 81)
    base = -(tw._monogaussian(x, 1.0, -1.9, 1.2) + tw._monogaussian(x, 1.0, 1.9, 1.2))
    values = base + rng.normal(0, 0.05, size=(n, len(x)))
    xyz = rng.uniform(0, 30, size=(n, 3))
    distances, neighbors = tw.radius_neighbors(xyz, 12, max_neighbors=n)
    return values, distances, neighbors, x


def test_run_chunks_matches_serial_and_shares_large_arrays(monkeypatch):
    values, distances, neighbors, x = _bilayer_tables()
    args = (values, distances, neighbors, x, False, None, False, None)
    tw.init_worker(*args)
    serial = tw.fit_triangle_chunk(list(range(len(values))))
    monkeypatch.setattr(parallel, "SHARE_BYTES", 0)       # force the memory-map path
    out = parallel.run_chunks(tw.fit_triangle_chunk, len(values), tw.init_worker, args,
                              cores=2, min_chunk=7)
    assert len(out) == len(values)
    np.testing.assert_array_equal(np.array(out, float), np.array(serial, float))


def test_worker_count():
    assert parallel.worker_count(3) == 3
    assert parallel.worker_count(0) == 1
    assert parallel.worker_count(None) >= 1
