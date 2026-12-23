"""The multi-wavelength joint standard-size driver (joint-inversion 8b, #572).

The exposures, the joint model and the registrations of the cell. No dataset is loaded and no cell
script is run.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "ruff.toml").exists())
for _p in (ROOT, ROOT / "scripts" / "misc", ROOT / "scripts" / "misc" / "tooling"):
    sys.path.insert(0, str(_p))
import catalogue_lifecycle as lc  # noqa: E402
from likelihood_breakdown import multi_dataset_joint_colour_standard as mc  # noqa: E402
from simulators import multi_dataset_joint_colour as sim  # noqa: E402

import _production_config as pc  # noqa: E402
from instruments.imaging import INSTRUMENTS  # noqa: E402


def test_exposures():
    assert [e["band"] for e in sim.EXPOSURES] == ["F814W", "F160W"] * 2
    assert [sim.exposure_file(i) for i in range(4)] == [
        ("F814W", ""),
        ("F160W", ""),
        ("F814W", "_1"),
        ("F160W", "_1"),
    ]
    assert INSTRUMENTS[sim.BAND_INSTRUMENTS["F160W"]]["pixel_scale"] == 0.13
    # Both bands cover the same sky, because the mesh is built from the reference's mask.
    assert len({INSTRUMENTS[i]["mask_radius"] for i in sim.BAND_INSTRUMENTS.values()}) == 1


@pytest.mark.parametrize("coupled", [True, False])
def test_joint_model(coupled):
    al = pytest.importorskip("autolens")
    if not hasattr(al.reg, "ColourDifference"):
        pytest.skip("the installed PyAutoLens has no colour regularization")

    preset = pc.standard_size_preset(pc.STANDARD_FAMILY["delaunay"], "hst")
    imaging = pc.production_model(preset, 3.5, pc.production_mesh(preset, n_vertices=1280))
    bands = ["F814W", "F160W", "F814W", "F160W"]
    model = mc.joint_model(
        {"model": imaging, "preset": preset}, bands, [al.DatasetModel()] * 4, coupled=coupled
    )

    regularizations = [d.galaxies.source.pixelization.regularization for d in model.datasets]
    per_band = len(regularizations[0].priors)
    assert per_band > 0
    # One regularization per band, plus the coefficient and flux scale of the coupling.
    assert model.prior_count == imaging.prior_count + per_band + (2 if coupled else 0)
    assert regularizations[0].priors == regularizations[2].priors
    assert regularizations[1].priors == regularizations[3].priors
    assert not set(regularizations[0].priors) & set(regularizations[1].priors)

    # The profiled draw is the imaging cell's for every parameter they share.
    joint = pc.iid_instances(model, 1, preset)[0].datasets[1].galaxies
    assert joint.lens.mass.einstein_radius == (
        pc.iid_instances(imaging, 1, preset)[0].galaxies.lens.mass.einstein_radius
    )


def test_matrices_replace_those_of_the_inversion():
    inversion = SimpleNamespace(
        curvature_matrix=1, data_vector=2, regularization_matrix=3, params=4
    )
    replaced = mc._Matrices(inversion, [10, 20, 30])
    assert mc.matrices_of([replaced]) == [(10, 20, 30)]
    assert replaced.params == 4
    assert mc.matrices_of([inversion]) == [(1, 2, 3)]


def test_registrations():
    text = (ROOT / "catalogue" / "registry.json").read_text()
    patterns = json.loads(text)["model_patterns"]
    # Models are matched by substring, in order.
    assert patterns.index("delaunay_joint_colour") < patterns.index("delaunay_joint")
    assert "multi_dataset/delaunay_joint_colour/hst_f160w" in text
    assert lc.STANDARD_SOURCE_PIXELS["delaunay_joint_colour"] == 1250


@pytest.mark.parametrize("numba", ["", "_numba"])
@pytest.mark.parametrize("measurement", ["runtime", "breakdown"])
def test_scripts_call_the_colour_driver(measurement, numba):
    path = ROOT / f"scripts/multi_dataset/delaunay_joint_colour/likelihood_{measurement}{numba}.py"
    text = path.read_text()
    assert "multi_dataset_joint_colour_standard import" in text
    assert "AUTOLENS_PROFILING_SMOKE" in text
