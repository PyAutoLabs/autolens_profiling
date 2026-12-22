"""The joint multi-dataset standard-size driver (joint-inversion 4b, #568).

The exposures (design D12), the breakdown estimate and the registrations of the cell. Fixtures only:
no dataset is loaded and no cell script is run.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "ruff.toml").exists())
for _p in (ROOT, ROOT / "scripts" / "misc", ROOT / "scripts" / "misc" / "tooling"):
    sys.path.insert(0, str(_p))
import catalogue_lifecycle as lc  # noqa: E402
from likelihood_breakdown import multi_dataset_joint_standard as mj  # noqa: E402
from simulators.multi_dataset_joint import EXPOSURES  # noqa: E402

import _production_config as pc  # noqa: E402


def test_exposures_are_design_d12():
    assert mj.N_DATASETS == len(EXPOSURES) == 4
    assert EXPOSURES[0] == {"grid_offset": (0.0, 0.0), "grid_rotation_angle": 0.0, "psf_scale": 1.0}
    # Sub-pixel at Euclid's 0.1 arcsec / pixel, all different, with rolls spanning 0.5 degrees.
    assert all(abs(v) < 0.1 for e in EXPOSURES for v in e["grid_offset"])
    assert len({e["grid_offset"] for e in EXPOSURES}) == 4
    rolls = [e["grid_rotation_angle"] for e in EXPOSURES]
    assert max(rolls) - min(rolls) == pytest.approx(0.5)


def test_joint_total_counts_the_shared_steps_once():
    steps = {
        "Curvature matrix (F)": 0.2,
        "Data vector (D)": 0.1,
        "Regularization matrix (H)": 0.5,
        "Regularized reconstruction": 1.0,
    }
    total = mj.joint_total(steps, 4)
    assert total["per_dataset_s"] == pytest.approx(0.3)
    assert total["shared_s"] == pytest.approx(1.5)
    assert total["total_s"] == pytest.approx(1.5 + 4 * 0.3)
    assert mj.joint_total(steps, 1)["total_s"] == pytest.approx(sum(steps.values()))


def test_every_shared_step_is_a_step_of_a_committed_imaging_breakdown():
    # A step renamed in an imaging breakdown would otherwise be counted once per exposure.
    names = set()
    for path in (ROOT / "results/imaging/delaunay/euclid").glob("*/*/breakdown.json"):
        names |= set(json.loads(path.read_text())["steps"])
    assert mj.SHARED_STEPS <= names


def test_registrations():
    registry = json.loads((ROOT / "catalogue" / "registry.json").read_text())
    patterns = registry["model_patterns"]
    # Models are matched by substring, in order.
    assert patterns.index("delaunay_joint") < patterns.index("delaunay")
    assert "multi_dataset/delaunay_joint/euclid" in (ROOT / "catalogue/registry.json").read_text()
    assert lc.STANDARD_SOURCE_PIXELS["delaunay_joint"] == 1250


@pytest.mark.parametrize("numba", ["", "_numba"])
@pytest.mark.parametrize("measurement", ["runtime", "breakdown"])
def test_scripts_call_the_joint_driver(measurement, numba):
    path = ROOT / f"scripts/multi_dataset/delaunay_joint/likelihood_{measurement}{numba}.py"
    text = path.read_text()
    assert "multi_dataset_joint_standard import" in text
    assert "AUTOLENS_PROFILING_SMOKE" in text


def test_the_dense_twin_never_builds_a_sparse_operator():
    class Dataset:
        sparse_operator = "attached"

        def sparse_operator_for(self, xp, needs_operator, settings=None):
            return "built on first use"

    dataset = Dataset()
    twin = pc.numpy_dense_twin(dataset)
    assert twin.sparse_operator is None
    assert twin.sparse_operator_for(xp=None, needs_operator=True, settings=None) is None
    assert dataset.sparse_operator_for(None, True) == "built on first use"
