"""``property_cell`` on a model whose profiles share priors, as an MGE lens light does."""

import autofit as af
import autolens as al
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
