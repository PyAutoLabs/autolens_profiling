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


def small_cell(kind):
    """A 20 x 20 pixel interferometer with a small pixelized source: ``fit_from`` as the hunt calls it."""
    grid = al.Grid2D.uniform(shape_native=(20, 20), pixel_scales=0.4)
    uv = np.random.default_rng(0).normal(scale=5e4, size=(60, 2))
    lens = al.Galaxy(redshift=0.5, mass=al.mp.IsothermalSph(einstein_radius=1.6))
    light = al.Galaxy(redshift=1.0, bulge=al.lp.Gaussian(centre=(0.1, 0.1), sigma=0.3))
    simulator = al.SimulatorInterferometer(
        uv_wavelengths=uv,
        exposure_time=300.0,
        noise_sigma=1.0,
        noise_seed=1,
        transformer_class=al.TransformerDFT,
    )
    tracer = al.Tracer(galaxies=[lens, light])
    data = simulator.via_tracer_from(tracer=tracer, grid=grid)
    mask = al.Mask2D.circular(shape_native=(20, 20), pixel_scales=0.4, radius=3.5)
    dataset = al.Interferometer(
        data=data.data,
        noise_map=data.noise_map,
        uv_wavelengths=uv,
        real_space_mask=mask,
        transformer_class=al.TransformerDFT,
    )
    adapt_image = tracer.image_2d_from(grid=grid).apply_mask(mask=mask)

    def fit_from(vector, whole_counts=False):
        if kind == "rectangular":
            mesh = al.mesh.RectangularBilinearAdaptImage(shape=(6, 6), weight_power=1.0)
            regularization = al.reg.Adapt(1.0, 5.0, smooth_counts=not whole_counts)
            points = None
        else:
            points = al.image_mesh.Overlay(shape=(6, 6)).image_plane_mesh_grid_from(mask=mask)
            mesh = al.mesh.Delaunay(pixels=points.shape[0])
            regularization = al.reg.AdaptSplit(1.0, 5.0, smooth_counts=not whole_counts)
        pixelization = al.Pixelization(mesh=mesh, regularization=regularization)
        source = al.Galaxy(redshift=1.0, pixelization=pixelization)
        mass = al.mp.IsothermalSph(centre=(0.01, 0.02), einstein_radius=float(vector[0]))
        images = {"galaxy_image_dict": {source: adapt_image}}
        if points is not None:
            images["galaxy_image_plane_mesh_grid_dict"] = {source: points}
        return al.FitInterferometer(
            dataset=dataset,
            tracer=al.Tracer(galaxies=[al.Galaxy(redshift=0.5, mass=mass), source]),
            adapt_images=al.AdaptImages(**images),
            settings=al.Settings(nnls_warm_start_memo=False),
        )

    return fit_from


@pytest.mark.parametrize("kind", ["rectangular", "delaunay"])
def test_the_comparison_adds_up_to_the_change_in_log_evidence(kind):
    fit_from = small_cell(kind)
    row = interferometer_pairs.compare(fit_from, [1.6], [1.61])
    change = fit_from([1.61]).log_evidence - fit_from([1.6]).log_evidence
    assert row["step"] == pytest.approx(change, abs=1e-6) and abs(change) > 1e-6
    assert sum(row["terms"].values()) == pytest.approx(row["step"], abs=1e-9)
    assert row["regularization_matrix"]["entries_changed"] > 0
    same = interferometer_pairs.compare(fit_from, [1.6], [1.6])
    assert same["step"] == 0.0 and same["step_from_mapping_only"] == pytest.approx(0.0, abs=1e-9)
