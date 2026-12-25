"""
Is the MGE gradient wrong at a perfect circle? The slope on each side of ``ell_comps`` = 0.

``lp.Gaussian`` has width ``sigma / sqrt(q)`` in the eccentric radius, so its exponent contains
``|ell_comps| r^2 / sigma^2``: a cone at the circle. This script measures the slope of the
``imaging/mge/hst`` log likelihood on each side of the circle, for the 4 ellipticity parameters of the
real 8-parameter model, and compares them with autodiff. ``--kink-free`` replaces the width by
``sigma`` (in this process only), which removes the cone and nothing else at ``q = 1``.

Run (about 1 minute each)::

    python scripts/misc/gradient/circle_kink.py --output shipped.json
    python scripts/misc/gradient/circle_kink.py --kink-free --output kink_free.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

#: Traced ``ell_comps`` that are exactly (0, 0) are moved by this much (``autogalaxy.convert._ORIGIN_NUDGE``).
NUDGE = 1e-8
STEP = 1e-6


def kink_free_gaussian(radii, sigma, axis_ratio, xp=np):
    """``autogalaxy.profiles.radial.gaussian`` with a width that does not depend on ``axis_ratio``."""
    return xp.exp(-0.5 * xp.square(radii / sigma))


def slopes_from(f, value: float, grad, step: float = STEP) -> list[dict]:
    """The one-sided and central slopes of ``f`` at 0 for each ``ell_comps`` of (centre, ell_comps) x galaxies.

    A galaxy left at the circle is still nudged along its second component, so ``value`` is corrected to
    the reference point each parameter is moved from.
    """
    n = len(grad)
    rows = []
    for i in [i for i in range(n) if i % 4 in (2, 3)]:
        own = 4 * (i // 4) + 3
        reference = value - NUDGE * float(grad[own])
        e = np.zeros(n)
        e[i] = step
        plus, minus = float(f(e)), float(f(-e))
        rows.append(
            {
                "galaxy": i // 4,
                "ell_comps": i % 4 - 2,
                "autodiff": float(grad[i]),
                "right": (plus - reference) / step,
                "left": (reference - minus) / step,
                "central": (plus - minus) / (2 * step),
            }
        )
    return rows


def main() -> None:
    root = next(p for p in Path(__file__).resolve().parents if (p / "ruff.toml").exists())
    sys.path[:0] = [str(root / "scripts" / "misc"), str(root)]

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kink-free", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import autolens as al
    import jax
    import jax.numpy as jnp
    from autogalaxy.profiles import radial
    from cell_builders.imaging_mge import build_analysis, build_model, prepare_dataset
    from simulators.imaging import INSTRUMENTS

    jax.config.update("jax_enable_x64", True)
    if args.kink_free:
        radial.gaussian = kink_free_gaussian

    path = root / "dataset" / "imaging" / "hst"
    dataset = prepare_dataset(
        al.Imaging.from_fits(
            data_path=path / "data.fits",
            psf_path=path / "psf.fits",
            noise_map_path=path / "noise_map.fits",
            pixel_scales=INSTRUMENTS["hst"]["pixel_scale"],
        ),
        use_sparse_operator=False,
    )
    model = build_model()
    analysis = build_analysis(dataset)
    medians = np.array(model.physical_values_from_prior_medians, dtype=float)
    assert medians.shape == (8,) and not medians.any()

    def log_likelihood(vector):
        return analysis.log_likelihood_function(
            instance=model.instance_from_vector(vector=vector, xp=jnp)
        )

    forward = jax.jit(log_likelihood)
    value, grad = jax.jit(jax.value_and_grad(log_likelihood))(jnp.asarray(medians))
    doc = {
        "likelihood": "imaging/mge/hst",
        "kink_free": args.kink_free,
        "step": STEP,
        "log_likelihood": float(value),
        "slopes": slopes_from(lambda x: forward(jnp.asarray(x)), float(value), grad),
    }
    args.output.write_text(json.dumps(doc, indent=2) + "\n")
    for row in doc["slopes"]:
        print(row)


if __name__ == "__main__":
    main()
