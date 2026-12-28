"""The ranked mesh with one part replaced: unchanged at the reference, and what each part does when rays swap."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

pytest.importorskip("jax")
rectangular = pytest.importorskip("autoarray.inversion.mesh.interpolator.rectangular")

from gradient import rank_parts  # noqa: E402

RNG = np.random.default_rng(1)
POINTS = RNG.normal(size=(40, 2))
QUERIES = np.linspace(-2.0, 2.0, 801)[:, None] * np.ones((1, 2))


@pytest.fixture(autouse=True)
def _x64():
    import jax

    before = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", before)


def _weights():
    weights = np.random.default_rng(2).uniform(0.1, 1.0, size=40)
    return weights / weights.sum()


def _positions(points, variant, reference=None):
    import jax.numpy as jnp

    forward, _, found = rank_parts.rank_transforms(
        jnp.asarray(points), jnp.asarray(_weights()), variant, reference, rectangular
    )
    return np.asarray(forward(jnp.asarray(QUERIES))), found


def _at_gap(gap):
    """``POINTS`` with the closest two rays of the first axis ``gap`` apart (negative: swapped)."""
    order = np.argsort(POINTS[:, 0])
    k = int(np.argmin(np.diff(POINTS[order, 0])))
    points = POINTS.copy()
    points[order[k + 1], 0] = points[order[k], 0] + gap
    return points


def test_no_part_replaced_is_the_library_mesh():
    import jax.numpy as jnp

    library, _ = rectangular.create_transforms_rank(
        jnp.asarray(POINTS), mesh_weight_map=jnp.asarray(_weights()), xp=jnp
    )
    assert _positions(POINTS, ["library"])[0] == pytest.approx(
        np.asarray(library(jnp.asarray(QUERIES))), abs=1e-14
    )


@pytest.mark.parametrize("variant", ("slot_weights", "fixed_gaps", "slot_weights+fixed_gaps"))
def test_the_mesh_does_not_change_at_the_reference(variant):
    plain, found = _positions(POINTS, ["library"])
    assert _positions(POINTS, variant.split("+"), found)[0] == pytest.approx(plain, abs=1e-12)


@pytest.mark.parametrize(
    "variant, steps",
    (("library", True), ("fixed_gaps", True), ("slot_weights", False), ("equal_weights", False)),
)
def test_only_unequal_weights_make_a_swap_step(variant, steps):
    before, found = _positions(_at_gap(1e-9), [variant])
    after, _ = _positions(_at_gap(-1e-9), [variant], found)
    change = np.abs(after - before).max()
    assert change > 1e-4 if steps else change < 1e-6


def test_the_quick_kernel_sum_is_the_library_s():
    import jax.numpy as jnp

    points = jnp.asarray(np.random.default_rng(3).normal(size=(3000, 2)))
    weights = jnp.full(3000, 1.0 / 3000)
    h = (points.max(axis=0) - points.min(axis=0)) / 35
    q = points[jnp.arange(12_000) % 3000] * 0.99
    library = rectangular._kernel_cdf_blocked(q=q, points=points, w=weights, h=h, block_size=512)
    quick = rank_parts.kernel_sum(q, points, weights, h, 512)
    assert np.asarray(quick) == pytest.approx(np.asarray(library), abs=1e-9)
