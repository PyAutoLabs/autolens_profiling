"""Why the MGE gradient check fails at a perfect circle: ``lp.Gaussian`` has a cone there, ``lp.Sersic`` does not."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_misc = Path(__file__).resolve().parents[2]
if str(_misc) not in sys.path:
    sys.path.insert(0, str(_misc))

from gradient import circle_kink  # noqa: E402

jax = pytest.importorskip("jax")
ag = pytest.importorskip("autogalaxy")


def _slopes(cls, **kwargs):
    """(autodiff, right, left) of a weighted image sum along ``ell_comps[1]``, at the circle."""
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    grid = ag.Grid2D.uniform(shape_native=(20, 20), pixel_scales=0.2, over_sample_size=1)
    weights = jnp.asarray(np.random.default_rng(0).normal(size=400))

    def f(e1):
        profile = cls(ell_comps=(0.0, e1), **kwargs)
        return jnp.sum(weights * profile.image_2d_from(grid=grid, xp=jnp).array)

    f_jit, step = jax.jit(f), 1e-5
    middle = float(f_jit(1e-12))
    right = (float(f_jit(step)) - middle) / step
    left = (middle - float(f_jit(-step))) / step
    return float(jax.grad(f)(0.0)), right, left


def test_gaussian_autodiff_is_the_slope_on_one_side_of_a_kink():
    autodiff, right, left = _slopes(ag.lp.Gaussian, sigma=0.6)
    assert abs(right - left) > 0.1 * abs(autodiff)
    assert autodiff == pytest.approx(right, rel=1e-3)


def test_sersic_is_smooth_through_the_circle():
    autodiff, right, left = _slopes(ag.lp.Sersic, effective_radius=0.6, sersic_index=2.0)
    assert right == pytest.approx(left, rel=1e-3)
    assert autodiff == pytest.approx(right, rel=1e-3)


def test_the_kink_free_width_removes_the_kink(monkeypatch):
    from autogalaxy.profiles import radial

    monkeypatch.setattr(radial, "gaussian", circle_kink.kink_free_gaussian)
    autodiff, right, left = _slopes(ag.lp.Gaussian, sigma=0.6)
    assert right == pytest.approx(left, rel=1e-3)
    assert autodiff == pytest.approx(right, rel=1e-3)
