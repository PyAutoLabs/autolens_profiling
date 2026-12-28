"""The points and the step hunt of the interferometer property checks."""

import autofit as af
import autolens as al
import numpy as np
import pytest
from hazards import interferometer_pairs, property_cell


def model_with(source):
    mass = af.Model(al.mp.Isothermal)
    lens = af.Model(al.Galaxy, redshift=0.5, mass=mass)
    return af.Collection(galaxies=af.Collection(lens=lens, source=source))


def test_the_truth_has_the_simulated_source_light():
    bulge = al.model_util.mge_model_from(
        mask_radius=3.5, total_gaussians=5, centre_prior_is_uniform=False, centre=(0.1, 0.1)
    )
    model = model_with(af.Model(al.Galaxy, redshift=1.0, bulge=bulge))
    galaxies = model.instance_from_vector(
        property_cell.interferometer_point(model, truth=True)
    ).galaxies
    assert galaxies.lens.mass.einstein_radius == 1.6
    gaussian = galaxies.source.bulge.profile_list[0]
    assert gaussian.centre == pytest.approx((0.1, 0.1))
    expected = al.convert.ell_comps_from(axis_ratio=0.8, angle=60.0)
    assert gaussian.ell_comps == pytest.approx(expected)


def test_the_ordinary_point_moves_the_lens_and_leaves_the_mesh_and_regularization():
    mesh = af.Model(al.mesh.RectangularBilinearAdaptImage, shape=(5, 5))
    mesh.weight_power = af.UniformPrior(lower_limit=0.0, upper_limit=10.0)
    pixelization = af.Model(al.Pixelization, mesh=mesh, regularization=al.reg.Adapt)
    model = model_with(af.Model(al.Galaxy, redshift=1.0, pixelization=pixelization))
    truth, point, other = (
        np.array(property_cell.interferometer_point(model, **k))
        for k in ({"truth": True}, {"truth": False}, {"truth": False, "seed": 1})
    )
    lens = np.array(["mass" in path for path in model.unique_prior_paths])
    assert (point[lens] != truth[lens]).all() and (other[lens] != point[lens]).all()
    assert (point[~lens] == np.array(model.physical_values_from_prior_medians)[~lens]).all()


def test_a_step_is_narrowed_to_its_place_and_size():
    def f(t):
        return -100 * t**2 + (0.01 if t > 0.00123 else 0.0)

    ts = np.linspace(-0.02, 0.02, 41)
    row = {"half_width": 0.02, "values": [f(t) for t in ts]}
    ((low, high),) = interferometer_pairs.most_irregular(row, 1)
    low, high, step = interferometer_pairs.narrow(f, low, high)
    assert low <= 0.00123 <= high and high - low <= interferometer_pairs.FINEST
    assert step == pytest.approx(0.01, rel=1e-3)


@pytest.mark.parametrize("place", [1e-6, 1e-3 - 1e-6, 5e-4])
def test_a_step_in_the_first_or_last_part_is_not_lost(place):
    low, high, step = interferometer_pairs.narrow(lambda t: float(t > place), 0.0, 1e-3)
    assert low <= place <= high and step == 1.0


def test_a_smooth_slice_leaves_no_step():
    low, high, step = interferometer_pairs.narrow(lambda t: np.sin(50 * t), 0.0, 1e-3)
    assert abs(step) < 1e-7


def test_a_line_in_prior_place_follows_a_log_uniform_prior_and_never_leaves_it():
    model = af.Model(al.reg.Adapt)
    model.inner_coefficient = af.LogUniformPrior(lower_limit=1e-6, upper_limit=1e6)
    model.outer_coefficient = af.LogUniformPrior(lower_limit=1e-6, upper_limit=1e6)
    model.signal_scale = af.UniformPrior(lower_limit=0.0, upper_limit=1.0)
    parameters = property_cell.parameters_from(model)
    theta = [1.0, 1e-3, 0.5]
    assert property_cell.prior_place(parameters, theta) == pytest.approx([0.5, 0.25, 0.5])
    line = property_cell.prior_place_line(parameters, theta, [1.0, 0.0, 0.0])
    assert line(0.0) == pytest.approx(theta)
    assert line(0.02)[0] * line(-0.02)[0] == pytest.approx(1.0)
    assert line(0.02)[1:] == pytest.approx(theta[1:])
    assert line(1.0)[0] <= 1e6 and line(-1.0)[0] >= 1e-6
