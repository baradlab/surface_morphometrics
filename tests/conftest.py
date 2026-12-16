"""Shared test configuration.

pycurv (and graph-tool / pymeshlab) are conda-only, so the pip-based GitHub CI runs
without them. Tests that need them skip with ``pytest.importorskip``; this file makes
that loud instead of silent, so a green CI run is not mistaken for coverage of the
pycurv-touching steps.
"""
import importlib.util
import os

PYCURV_STEPS = ("pycurv / curvature", "refine_mesh", "accept_refinement",
                "distances_orientations", "flip_normals / manual_flip")


def _have(module):
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


HAVE_PYCURV = _have("pycurv")


def pytest_report_header(config):
    if not HAVE_PYCURV:
        return "pycurv: NOT INSTALLED - tests that need it will be skipped"
    return "pycurv: installed"


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    if HAVE_PYCURV:
        return
    skipped = terminalreporter.stats.get("skipped", [])
    n = sum(1 for r in skipped if "pycurv" in str(getattr(r, "longrepr", "")))
    message = (f"pycurv is not installed, so {n} test module(s) that need it were skipped. "
               "Changes to pycurv-touching steps (" + ", ".join(PYCURV_STEPS) + ") must be "
               "tested locally in the conda environment (see environment.yml).")
    terminalreporter.write_sep("=", "WARNING: pycurv not installed", yellow=True, bold=True)
    terminalreporter.write_line(message, yellow=True)
    if os.environ.get("GITHUB_ACTIONS") == "true":
        # Shows as an annotation on the workflow run and the pull request.
        terminalreporter.write_line(f"::warning title=pycurv not installed::{message}")
