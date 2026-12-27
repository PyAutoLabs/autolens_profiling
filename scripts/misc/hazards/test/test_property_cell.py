"""``property_cell`` on a model whose profiles share priors, as an MGE lens light does."""

import autofit as af
import autolens as al
import numpy as np
import pytest
from hazards import property_cell


def shared_model():
    bulge = al.model_util.mge_model_from(
        mask_radius=3.0, total_gaussians=5, gaussian_per_basis=2, centre_prior_is_uniform=True
    )
    lens = af.Model(al.Galaxy, redshift=0.5, bulge=bulge, mass=al.mp.Isothermal)
    return af.Collection(galaxies=af.Collection(lens=lens))


def test_a_prior_that_profiles_share_is_named_once():
    model = shared_model()
    assert len(model.paths) > model.total_free_parameters
    names = property_cell.parameters_from(model).names
    assert len(set(names)) == len(names) == model.total_free_parameters


def test_imaging_truth_vector_builds_the_simulated_lens():
    model = shared_model()
    lens = model.instance_from_vector(property_cell.imaging_truth_vector(model)).galaxies.lens
    assert lens.mass.einstein_radius == 1.6
    assert lens.mass.centre == (0.0, 0.0)
    expected = al.convert.ell_comps_from(axis_ratio=0.9, angle=45.0)
    assert lens.mass.ell_comps == pytest.approx(expected)
    for gaussian in lens.bulge.profile_list:
        assert gaussian.ell_comps == pytest.approx(expected)


def test_imaging_truth_vector_gives_an_mge_source_its_own_shape():
    from cell_builders.imaging_mge import build_model

    model = build_model()
    galaxies = model.instance_from_vector(property_cell.imaging_truth_vector(model)).galaxies
    expected = al.convert.ell_comps_from(axis_ratio=0.8, angle=60.0)
    assert galaxies.source.bulge.profile_list[0].ell_comps == pytest.approx(expected)
    assert galaxies.lens.bulge.profile_list[0].ell_comps[0] == pytest.approx(1 / 19)


def test_prior_width_slices_test_a_small_parameter_beside_a_large_one():
    """A jump in a parameter of width 0.01, beside one of value 200 that takes the standard move."""
    parameters = property_cell.Parameters(
        names=("large", "small"),
        limits=((-np.inf, np.inf),) * 2,
        widths=(10.0, 0.01),
        from_unit=lambda u: u,
    )
    theta = np.array([200.0, 0.0])
    likelihood = property_cell.Likelihood(
        call=lambda t: -(((t[0] - 190) / 10) ** 2) + float(t[1] > 1e-3)
    )
    standard = property_cell.properties.smoothness(likelihood, parameters, theta, point="p")
    assert not any(s["class"] == "jump" for s in standard["details"]["slices"])
    scaled = property_cell.prior_width_slices(likelihood, parameters, theta, point="p")
    wide = [s for s in scaled["details"]["slices"] if s["window"] == "wide"]
    assert any(s["class"] == "jump" for s in wide)


def test_central_draw_is_the_first_draw_of_the_group_cells():
    from cell_builders import galaxy_group

    model = galaxy_group.build_model("multi_galaxy", "mge")
    unit = galaxy_group.iid_instances(model, 1)[0][1]
    assert property_cell.central_draw(model) == pytest.approx(model.vector_from_unit_vector(unit))
    assert property_cell.central_draw(model, seed=1) != property_cell.central_draw(model)


def test_point_seed_reads_the_flag():
    assert property_cell.point_seed(7, argv=["x"]) == 7
    assert property_cell.point_seed(7, argv=["x", "--point-seed=3"]) == 3


def test_floor_mge_widths_moves_one_galaxy_and_no_parameter():
    from cell_builders.imaging_mge import build_model

    model = build_model()
    free, vector = model.total_free_parameters, property_cell.imaging_truth_vector(model)
    property_cell.floor_mge_widths(model, 0.01, galaxy="source")
    assert model.total_free_parameters == free
    galaxies = model.instance_from_vector(vector).galaxies
    source = [g.sigma for g in galaxies.source.bulge.profile_list]
    assert min(source) == pytest.approx(0.01) and max(source) == pytest.approx(3.5)
    assert len(set(source)) == 20
    assert min(g.sigma for g in galaxies.lens.bulge.profile_list) == pytest.approx(1e-4)


def test_imaging_truth_vector_refuses_a_parameter_it_does_not_know():
    model = af.Collection(galaxies=af.Collection(source=af.Model(al.lp.Sersic)))
    with pytest.raises(ValueError, match="no true value"):
        property_cell.imaging_truth_vector(model)


def test_imaging_point_is_near_the_truth_but_not_symmetric():
    model = shared_model()
    truth = property_cell.imaging_truth_vector(model)
    point = property_cell.imaging_point(model)
    assert point == property_cell.imaging_point(model)
    assert point == pytest.approx(truth, abs=0.02)
    assert all(a != b for a, b in zip(point, truth))
