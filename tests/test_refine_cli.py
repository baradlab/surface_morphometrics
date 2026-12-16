"""`refine_mesh` command-line options override the config, which overrides the
package defaults (before 2.0.0b7 the merged defaults silently beat -n / -d / --xcorr)."""
import pytest
import yaml
from click.testing import CliRunner

# refine_mesh imports pycurv at module load (conda-only; absent in pip CI).
pytest.importorskip("pycurv")
from surface_morphometrics.refine_mesh import refine_mesh_cli  # noqa: E402


def _settings(tmp_path, *args, refinement=None):
    (tmp_path / "tomos").mkdir()
    (tmp_path / "work").mkdir()
    config = {"seg_dir": str(tmp_path) + "/", "tomo_dir": str(tmp_path / "tomos") + "/",
              "work_dir": str(tmp_path / "work") + "/",
              "segmentation_values": {"OMM": 1}}
    if refinement:
        config["mesh_refinement"] = refinement
    cfg = tmp_path / "config.yml"
    cfg.write_text(yaml.safe_dump(config))
    r = CliRunner().invoke(refine_mesh_cli, [str(cfg), "-f", *args])
    return r.output


def test_package_defaults(tmp_path):
    out = _settings(tmp_path)
    assert "Iterations: 6" in out and "Damping factor: 0.9" in out
    assert "Max total offset: 8 nm" in out
    assert "xcorr on iter(s) [1, 2, 3]" in out
    assert "Laplacian smoothing: 5 iterations, lambda=0.5" in out


def test_config_beats_defaults(tmp_path):
    out = _settings(tmp_path, refinement={"iterations": 4, "damping_factor": 0.5})
    assert "Iterations: 4" in out and "Damping factor: 0.5" in out


def test_command_line_beats_config(tmp_path):
    out = _settings(tmp_path, "-n", "2", "-d", "0.3", "--xcorr", "--max-offset", "3",
                    refinement={"iterations": 4, "damping_factor": 0.5})
    assert "Iterations: 2" in out and "Damping factor: 0.3" in out
    assert "cross-correlation (all 2 iterations)" in out
    assert "Max total offset: 3.0 nm" in out
