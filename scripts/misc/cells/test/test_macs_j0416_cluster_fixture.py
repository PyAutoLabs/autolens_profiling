"""The downloaded MACS J0416 fixture and its published model (autolens_profiling#555).

The catalogue is fetched from the authors' page into the gitignored cache on first use. A test
that needs it skips when the download itself fails (no network); a checksum mismatch fails.
"""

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

import macs_j0416_cluster  # noqa: E402
from _profile_cli import validate_macs_j0416_cluster  # noqa: E402


@pytest.fixture(scope="module")
def paths():
    try:
        return macs_j0416_cluster.fetch()
    except OSError as exc:
        pytest.skip(f"MACS J0416 catalogue not downloadable here: {exc}")


@pytest.fixture(scope="module")
def cell(paths):
    return cluster_standard.load_macs_j0416()


def _copy(paths, tmp_path):
    for name, path in paths.items():
        shutil.copyfile(path, tmp_path / name)
    return tmp_path


def test_pinned_inputs_parse_with_the_gallery_coverage(paths):
    loaded = validate_macs_j0416_cluster()
    assert len(loaded["components"]) == macs_j0416_cluster.N_LENSES
    assert len(loaded["families"]) == macs_j0416_cluster.N_FAMILIES
    assert sum(len(d.positions) for d in loaded["dataset_list"]) == macs_j0416_cluster.N_IMAGES
    assert len({float(d.redshift) for d in loaded["dataset_list"]}) == 57
    assert loaded["source_redshift"] == pytest.approx(6.629)
    # The four largest published dispersions, by potential index.
    assert macs_j0416_cluster.free_sigma_indices(loaded["components"]) == [0, 1, 3, 6]


@pytest.mark.parametrize("name", macs_j0416_cluster.INPUTS)
def test_edited_cache_stops_with_its_path(paths, tmp_path, name):
    folder = _copy(paths, tmp_path)
    path = folder / name
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="does not match the pinned MACS J0416") as exc:
        validate_macs_j0416_cluster(folder)
    assert str(path) in str(exc.value)
    assert "Delete" in str(exc.value)


def test_unreadable_catalogue_stops_with_its_folder(paths, tmp_path, monkeypatch):
    folder = _copy(paths, tmp_path)
    path = folder / "obs_arcs.cat"
    path.write_text(path.read_text() + "  999z  64.0  -24.0  0.3  0.4  90.0  1.0  25.0\n")
    monkeypatch.setitem(
        macs_j0416_cluster.SHA256,
        "obs_arcs.cat",
        hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    with pytest.raises(ValueError, match="Cannot read the MACS J0416 catalogue") as exc:
        validate_macs_j0416_cluster(folder)
    assert str(folder) in str(exc.value)


def test_family_subset_keeps_file_order_and_the_normalisation(paths):
    full = validate_macs_j0416_cluster()
    subset = validate_macs_j0416_cluster(n_families=8)
    assert [d.name for d in subset["dataset_list"]] == [
        macs_j0416_cluster.dataset_name(f) for f in list(full["families"])[:8]
    ]
    assert subset["dataset_list"][0].name == "point_1"
    assert subset["source_redshift"] == full["source_redshift"]
    with pytest.raises(ValueError, match="n_families"):
        validate_macs_j0416_cluster(n_families=89)


def test_a_family_subset_traces_as_the_full_model(cell):
    subset = cluster_standard.load_macs_j0416(n_families=2)
    assert subset["normalisation_plane"] and not cell["normalisation_plane"]
    assert len(subset["tracer"].planes) == 4
    fitted = cluster_standard.model(subset, solved=True, point_centres=[None] * 2)
    instance = fitted.instance_from_vector(vector=fitted.physical_values_from_prior_medians)
    model_tracer = al.Tracer(galaxies=list(instance.galaxies), cosmology=subset["cosmology"])
    for d, positions in zip(subset["dataset_list"], subset["positions_list"], strict=True):
        grid = al.Grid2DIrregular(positions)
        traced = []
        for tracer in (cell["tracer"], subset["tracer"], model_tracer):
            index = tracer.plane_index_via_redshift_from(redshift=float(d.redshift))
            traced.append(np.asarray(tracer.traced_grid_2d_list_from(grid=grid)[index]))
        np.testing.assert_allclose(traced[1], traced[0], atol=1e-9, rtol=0)
        np.testing.assert_allclose(traced[2], traced[0], atol=1e-9, rtol=0)


def test_prior_medians_are_the_published_model_and_reproduce_the_witness(cell):
    fitted = cluster_standard.model(cell, solved=True, point_centres=[None] * 88)
    assert fitted.prior_count == macs_j0416_cluster.N_FREE_SIGMA
    instance = fitted.instance_from_vector(vector=fitted.physical_values_from_prior_medians)
    model_tracer = al.Tracer(galaxies=list(instance.galaxies), cosmology=cell["cosmology"])
    assert len(model_tracer.planes) == 58
    sky = np.vstack([*cell["positions_list"], np.random.default_rng(1).uniform(-60, 60, (64, 2))])
    grid = al.Grid2DIrregular(sky)
    for expected, actual in zip(
        cell["tracer"].traced_grid_2d_list_from(grid=grid)[1:],
        model_tracer.traced_grid_2d_list_from(grid=grid)[1:],
        strict=True,
    ):
        np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=0)

    witness = macs_j0416_cluster.WITNESS
    name = macs_j0416_cluster.dataset_name(witness["family"])
    dataset = next(d for d in cell["dataset_list"] if d.name == name)
    fit = al.FitPointDataset(
        dataset=dataset,
        tracer=model_tracer,
        solver=None,
        fit_positions_cls=al.FitPositionsSourceSolved,
    )
    chi_squared_map = np.asarray(fit.positions.chi_squared_map)
    assert float(fit.positions.chi_squared) == pytest.approx(witness["chi_squared"], abs=0.01)
    image = list(dataset.image_ids).index(witness["image"])
    assert chi_squared_map[image] == pytest.approx(witness["image_chi_squared"], abs=0.01)


def test_dataset_choice_family_flag_and_solver_field(paths):
    assert cluster_standard.dataset_of(SimpleNamespace(instrument="macs_j0416")) == "macs_j0416"
    assert cluster_standard.cluster_families_of(SimpleNamespace(), "macs_j0416") is None
    assert (
        cluster_standard.cluster_families_of(SimpleNamespace(cluster_families=8), "macs_j0416") == 8
    )
    with pytest.raises(SystemExit):
        cluster_standard.cluster_families_of(SimpleNamespace(cluster_families=8), "pandora")
    assert cluster_standard.headline_n_timed("macs_j0416", "image_plane") == 20
    assert cluster_standard.headline_n_timed("macs_j0416", "source_plane") == 200

    settings = cluster_standard.solver_settings(True, "macs_j0416")
    half = settings["shape_native"][0] * settings["pixel_scales"] / 2
    centre = np.asarray(settings["origin"])
    x0, x1, y0, y1 = macs_j0416_cluster.FIELD
    assert np.all(np.abs(np.asarray([[y0, x0], [y1, x1]]) - centre) <= half - 10)
    positions = np.vstack(cluster_standard.load_macs_j0416()["positions_list"])
    assert np.all(np.abs(positions - centre) < half - 10)
    solver = cluster_standard.build_solver(settings, point_solver="certified")
    assert solver.y_min == pytest.approx(centre[0] - half)
    assert solver.x_max == pytest.approx(centre[1] + half)
