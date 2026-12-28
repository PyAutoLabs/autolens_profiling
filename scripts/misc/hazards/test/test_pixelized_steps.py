"""The parts of ``pixelized_steps.py`` that need no dataset."""

import numpy as np
from hazards import pixelized_steps as ps


def test_halve_finds_a_step_smaller_than_the_change_of_the_slope():
    def f(t):
        return 1000.0 * t + 0.01 * (t > 0.7123)

    low, high = ps.halve(f, 0.0, 1.0, slope=1000.0, finest=1.0e-9)
    assert low <= 0.7123 <= high
    assert high - low <= 1.0e-9
    assert abs(f(high) - f(low) - 0.01) < 1.0e-5


def test_swapped_rays():
    a = np.array([0.0, 2.0, 1.0, 3.0])
    assert ps.swapped_rays(a, a + 1.0e-9).size == 0
    assert ps.swapped_rays(a, np.array([0.0, 2.0, 2.1, 3.0])).tolist() == [1, 2]


def test_held_order_removes_the_step_of_a_rank_swap():
    from autoarray.inversion.mesh.interpolator import rectangular

    rng = np.random.default_rng(1)
    weights = rng.uniform(size=50)
    first = rng.normal(size=(50, 2))
    order = np.argsort(first[:, 0])
    i, j = order[20], order[21]
    first[j, 0] = first[i, 0] + 1.0e-9
    second = first.copy()
    second[j, 0] = first[i, 0] - 1.0e-9
    query = np.linspace(-1.0, 1.0, 400)[:, None] * np.ones(2)

    def cdf(points):
        return rectangular.create_transforms_rank(points, mesh_weight_map=weights)[0](query)

    before, after = cdf(first), cdf(second)
    assert np.abs(after - before).max() > 1.0e-3
    with ps.held_order(first):
        assert np.abs(cdf(second) - before).max() < 1.0e-12


def test_whole_counts_switches_the_smooth_counts_off():
    from autoarray.inversion.mappers.abstract import Mapper

    original = Mapper.pixel_signals_from
    with ps.whole_counts():
        assert Mapper.pixel_signals_from is not original
    assert Mapper.pixel_signals_from is original


def test_rays_that_tie():
    a = np.array([0.0, 1.0, 1.0 + 5.0e-12, 3.0])
    b = np.array([0.0, 1.0, 1.0 + 5.0e-13, 3.0])
    assert ps.rays_that_tie(a, a).size == 0
    assert ps.rays_that_tie(a, b).tolist() == [1, 2]
    assert ps.swapped_rays(a, b).size == 0
