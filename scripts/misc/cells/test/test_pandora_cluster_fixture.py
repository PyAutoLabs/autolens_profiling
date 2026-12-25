"""The pinned Pandora (Abell 2744) fixture and its reference model (autolens_profiling#549)."""

import hashlib
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import autolens as al
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "misc"))

from likelihood_breakdown import cluster_standard  # noqa: E402

import pandora_cluster  # noqa: E402
from _profile_cli import validate_pandora_cluster  # noqa: E402


def _copy(tmp_path):
    for filename in pandora_cluster.INPUTS:
        shutil.copyfile(pandora_cluster.DIRECTORY / filename, tmp_path / filename)
    return tmp_path


def test_pinned_inputs_load_with_their_readers():
    loaded = validate_pandora_cluster(pandora_cluster.DIRECTORY)
    assert {d.name: len(d.positions) for d in loaded["dataset_list"]} == (
        pandora_cluster.FAMILY_SIZES
    )
    assert sum(pandora_cluster.FAMILY_SIZES.values()) == 24
    assert len(loaded["members"].luminosities) == 188
    for filename in pandora_cluster.INPUTS:
        digest = hashlib.sha256((pandora_cluster.DIRECTORY / filename).read_bytes()).hexdigest()
        assert digest == pandora_cluster.SHA256[filename]


@pytest.mark.parametrize("filename", pandora_cluster.INPUTS)
def test_missing_or_edited_input_stops_with_its_path(tmp_path, filename):
    folder = _copy(tmp_path)
    path = folder / filename
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="does not match the reviewed Pandora") as exc:
        validate_pandora_cluster(folder)
    assert str(path) in str(exc.value)
    path.unlink()
    with pytest.raises(FileNotFoundError) as exc:
        validate_pandora_cluster(folder)
    assert str(path) in str(exc.value)


@pytest.mark.parametrize(
    "filename, contents, match",
    [
        ("scaling_galaxies.csv", "y,x,luminosity\n", "no member rows"),
        ("scaling_galaxies.csv", "y,x,luminosity\n1,2,0\n", "finite and positive"),
        ("mass.csv", "{invalid", "mass model"),
        ("point_datasets.csv", "name,y,x,positions_noise,redshift\n", "families"),
    ],
)
def test_unusable_input_stops_with_its_path(tmp_path, monkeypatch, filename, contents, match):
    folder = _copy(tmp_path)
    path = folder / filename
    path.write_text(contents)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setitem(pandora_cluster.SHA256, filename, digest)
    with pytest.raises(ValueError, match=match) as exc:
        validate_pandora_cluster(folder)
    assert str(path) in str(exc.value)


def test_prior_medians_are_the_gallery_model_and_reproduce_its_witness():
    cell = cluster_standard.load_cell(ROOT, "pandora")
    fitted = cluster_standard.model(cell, solved=True, point_centres=[None] * 7)
    assert fitted.prior_count == 11
    instance = fitted.instance_from_vector(vector=fitted.physical_values_from_prior_medians)
    model_tracer = al.Tracer(galaxies=list(instance.galaxies), cosmology=cell["cosmology"])
    sky = np.vstack([*cell["positions_list"], np.random.default_rng(1).uniform(-60, 60, (256, 2))])
    grid = al.Grid2DIrregular(sky)
    for expected, actual in zip(
        cell["tracer"].traced_grid_2d_list_from(grid=grid)[1:],
        model_tracer.traced_grid_2d_list_from(grid=grid)[1:],
        strict=True,
    ):
        np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=0)

    witness = pandora_cluster.WITNESS
    dataset = next(d for d in cell["dataset_list"] if d.name == witness["family"])
    fit = al.FitPointDataset(
        dataset=dataset,
        tracer=model_tracer,
        solver=None,
        fit_positions_cls=al.FitPositionsSourceSolved,
    )
    chi_squared_map = np.asarray(fit.positions.chi_squared_map)
    assert float(fit.positions.chi_squared) == pytest.approx(witness["chi_squared"], abs=0.01)
    assert chi_squared_map.max() == pytest.approx(witness["largest_image_chi_squared"], abs=0.01)


def test_dataset_choice_and_solver_field():
    assert cluster_standard.dataset_of(SimpleNamespace(instrument=None)) == "simple"
    assert cluster_standard.dataset_of(SimpleNamespace(instrument="pandora")) == "pandora"
    with pytest.raises(SystemExit):
        cluster_standard.dataset_of(SimpleNamespace(instrument="hst"))
    settings = cluster_standard.solver_settings(True, "pandora")
    half = settings["shape_native"][0] * settings["pixel_scales"] / 2
    positions = np.vstack(cluster_standard.load_pandora()["positions_list"])
    assert np.abs(positions).max() < half
    assert cluster_standard.solver_settings(True) == cluster_standard.STANDARD_SOLVER
