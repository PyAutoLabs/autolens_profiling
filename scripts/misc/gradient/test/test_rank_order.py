"""The rank mesh with a fixed order of rays: the library's mesh until two rays swap, and no step when they do."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

pytest.importorskip("jax")
rectangular = pytest.importorskip("autoarray.inversion.mesh.interpolator.rectangular")

from gradient import rank_order  # noqa: E402

TOLERANCE = rectangular._RANK_CDF_TIE_TOLERANCE
RNG = np.random.default_rng(1)
POINTS = RNG.normal(size=(40, 2))
WEIGHTS = RNG.uniform(0.1, 1.0, size=40)
WEIGHTS /= WEIGHTS.sum()


def _closest_pair():
    order = np.argsort(POINTS[:, 0])
    k = int(np.argmin(np.diff(POINTS[order, 0])))
    return order[k], order[k + 1]


def _positions(points, order=None, weights=WEIGHTS):
    """Where a fixed set of source coordinates falls on the mesh."""
    import jax.numpy as jnp

    weights = None if weights is None else jnp.asarray(weights)
    queries = jnp.linspace(-2.0, 2.0, 801)[:, None] * jnp.ones((1, 2))
    if order is None:
        transform, _ = rectangular.create_transforms_rank(
            jnp.asarray(points), mesh_weight_map=weights, xp=jnp
        )
    else:
        transform, _ = rank_order.transforms_in_order(
            jnp.asarray(points), jnp.asarray(order), weights, TOLERANCE, rectangular
        )
    return np.asarray(transform(queries))


def _at_gap(gap):
    """``POINTS`` with the closest two rays ``gap`` apart (negative: swapped)."""
    low, high = _closest_pair()
    points = POINTS.copy()
    points[high, 0] = points[low, 0] + gap
    return points


def test_fixed_order_is_the_library_mesh_until_a_swap():
    order = np.argsort(POINTS, axis=0)
    assert _positions(POINTS, order) == pytest.approx(_positions(POINTS), abs=1e-12)


def test_a_swap_does_not_step_a_mesh_whose_rays_count_the_same():
    order = np.argsort(POINTS, axis=0)
    assert _positions(POINTS, order, None) == pytest.approx(
        _positions(POINTS, None, None), abs=1e-12
    )
    before, after = _positions(_at_gap(1e-9), None, None), _positions(_at_gap(-1e-9), None, None)
    assert np.abs(before - after).max() < 1e-6


def test_a_swap_moves_the_library_mesh_and_not_the_fixed_order():
    order = np.argsort(_at_gap(1e-9), axis=0)
    before, after = _at_gap(1e-9), _at_gap(-1e-9)
    assert np.abs(_positions(before) - _positions(after)).max() > 1e-4
    assert np.abs(_positions(before, order) - _positions(after, order)).max() < 1e-6


def test_swaps_between_counts_rays_that_changed_place():
    assert rank_order.swaps_between(_at_gap(1e-9), _at_gap(2e-9)) == 0
    assert rank_order.swaps_between(_at_gap(1e-9), _at_gap(-1e-9)) == 2


def test_smooth_weights_keep_the_sum_and_the_ends_and_flatten_the_slope():
    t = np.array([0.0, 1e-6, 0.5, 1.0])
    straight = np.stack([t * 0.7, t * 0.3, (1 - t) * 0.7, (1 - t) * 0.3], axis=1)
    smooth = rank_order.smooth_weights(straight, np)
    row = smooth[:, 0] + smooth[:, 1]
    assert smooth.sum(axis=1) == pytest.approx(1.0)
    assert row == pytest.approx([0.0, 0.0, 0.5, 1.0], abs=1e-11)
