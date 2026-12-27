"""
Do rays changing order in the ranked rectangular mesh make the gradient check fail?
====================================================================================

The default adaptive rectangular mesh is placed by the rank of each source coordinate. This runs the gradient
check of a rectangular cell (``harness.check_point``: same directions, steps and rules as its ``gradient.json``)
with that one thing changed, in this process only::

    python scripts/misc/gradient/rank_order.py --variant library --out <file>.json \
        scripts/imaging/rectangular/gradient_breakdown.py --instrument euclid --standard-size --sparse

``--variant``:

* ``library``: nothing changed.
* ``fixed_order``: the rays keep the order they have at the point being checked. A ray that would overtake its
  neighbour waits beside it, so the mesh still moves with the rays, but no two of them swap.
* ``fixed_mesh``: the mesh is placed by the rays of the point being checked and does not move.

Pass the cell ``--rect-mesh rtu`` with ``library`` for the kernel mesh. ``--slice HALF_WIDTH N`` also records the
log likelihood on ``N`` even steps along the first direction, with the number of neighbouring rays that
swapped order between consecutive models. ``--points 1`` skips the second point.
"""

from __future__ import annotations

import argparse
import json
import runpy
import sys
import time
from pathlib import Path

_MISC = Path(__file__).resolve().parents[1]
if str(_MISC) not in sys.path:
    sys.path.insert(0, str(_MISC))

VARIANTS = ("library", "fixed_order", "fixed_mesh")


def transforms_in_order(points, order, weights, tolerance, rectangular):
    """``create_transforms_rank`` (JAX) with the rays in the given ``order`` instead of sorted. ``weights`` is None
    for a mesh that adapts to the density of the rays, where every ray counts the same.

    A ray that is below one before it in ``order`` is put level with it, which keeps the table sorted."""
    from functools import partial

    import jax
    import jax.numpy as jnp

    table = jax.lax.cummax(jnp.take_along_axis(points, order, axis=0), axis=0)
    if weights is None:
        n = points.shape[0]
        t = jnp.stack([jnp.arange(1, n + 1) / (n + 1)] * 2, axis=1)
    else:
        t = jnp.take_along_axis(jnp.stack([weights, weights], axis=1), order, axis=0)
        t = jnp.cumsum(t, axis=0)
    forward_points = jnp.concatenate([table, table[-1:] + tolerance])
    forward_t = jnp.concatenate([t, t[-1:]])
    return (
        partial(rectangular.forward_interp, forward_points, forward_t),
        partial(rectangular.reverse_interp, t, table),
    )


def swaps_between(first, second) -> int:
    """How many rays, over both axes, sit at another place in the order in ``second`` than in ``first``."""
    import numpy as np

    return int(sum((np.argsort(a) != np.argsort(b)).sum() for a, b in zip(first.T, second.T)))


class Likelihood:
    """The cell's likelihood as a function of its flat parameters, with one rank-mesh variant."""

    def __init__(self, f, params, variant: str):
        import jax
        from autoarray.inversion.mesh.interpolator import rectangular
        from jax.flatten_util import ravel_pytree

        self.theta, unravel = ravel_pytree(params)
        self.variant = variant
        self.reference = None
        self.seen: list = []
        self.used = None
        name = "create_transforms" if self._is_kernel(params) else "create_transforms_rank"
        shipped = getattr(rectangular, name)

        def patched(points, *args, xp, **kwargs):
            if not xp.__name__.startswith("jax"):
                return shipped(points, *args, xp=xp, **kwargs)
            self.seen.append(points)
            if self.used is None or variant == "library":
                return shipped(points, *args, xp=xp, **kwargs)
            if variant == "fixed_mesh":
                return shipped(self.used, *args, xp=xp, **kwargs)
            return transforms_in_order(
                points,
                xp.argsort(self.used, axis=0),
                kwargs.get("mesh_weight_map"),
                rectangular._RANK_CDF_TIE_TOLERANCE,
                rectangular,
            )

        setattr(rectangular, name, patched)

        def with_points(theta, reference):
            self.seen, self.used = [], reference
            value = f(unravel(theta))
            points, self.seen, self.used = self.seen[0], [], None
            return value, points

        self._trace = jax.jit(lambda theta: with_points(theta, None))
        self._forward = jax.jit(with_points)
        self._value_and_grad = jax.jit(jax.value_and_grad(with_points, has_aux=True))

    @staticmethod
    def _is_kernel(params) -> bool:
        return type(params.galaxies.source.pixelization.mesh).__name__.startswith("RectangularRTU")

    def anchor(self, theta) -> None:
        """Take the rays of ``theta`` as the ones whose order (or mesh) is kept."""
        import jax.numpy as jnp

        self.reference = self._trace(jnp.asarray(theta))[1]

    def points(self, theta):
        return self.value_and_points(theta)[1]

    def value_and_points(self, theta):
        import jax.numpy as jnp
        import numpy as np

        value, points = self._forward(jnp.asarray(theta), self.reference)
        return float(value), np.asarray(points)

    def value(self, theta) -> float:
        return self.value_and_points(theta)[0]

    def value_and_grad(self, theta):
        import jax.numpy as jnp
        import numpy as np

        (value, _), grad = self._value_and_grad(jnp.asarray(theta), self.reference)
        return float(value), np.asarray(grad, dtype=np.float64)


def slice_along(likelihood: Likelihood, theta, v, half_width: float, n: int) -> list[dict]:
    """The log likelihood at ``n`` even steps along ``v``, and the rays that changed place since the last one."""
    import numpy as np

    rows, last = [], None
    for t in np.linspace(-half_width, half_width, n):
        value, points = likelihood.value_and_points(theta + t * v)
        rows.append(
            {
                "t": float(t),
                "f": value,
                "moved": None if last is None else swaps_between(last, points),
            }
        )
        last = points
    return rows


def _median_s(fn, repeats: int = 5) -> float:
    import statistics

    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def run(f, params, args) -> dict:
    import numpy as np

    from gradient import harness

    gw = harness.gw
    likelihood = Likelihood(f, params, args.variant)
    first = np.asarray(likelihood.theta, dtype=np.float64)
    skip = harness.ForwardMode(likelihood.value, enabled=False)
    doc = {
        "variant": args.variant,
        "cell": sys.argv[1:],
        "n_parameters": int(first.size),
        "points": {},
    }
    start = time.perf_counter()
    places = {"first": first, "ordinary": harness.ordinary_theta(first)}
    for name in list(places)[: args.points]:
        theta = places[name]
        likelihood.anchor(theta)
        value, grad = likelihood.value_and_grad(theta)
        forward = likelihood.value(theta)
        if name == "first":
            doc["mesh"] = "kernel" if likelihood._is_kernel(params) else "ranked"
            doc["rays"] = int(likelihood.points(theta).shape[0])
            doc["forward_s"] = _median_s(lambda: likelihood.value(first))
            doc["value_and_grad_s"] = _median_s(lambda: likelihood.value_and_grad(first), 3)
            directions = list(harness.unit_directions(theta, gw.FD_SEED))
            doc["slices"] = [
                {"half_width": w, "rows": slice_along(likelihood, theta, directions[0], w, int(n))}
                for w, n in args.slice
            ]
        block = {
            "log_likelihood": forward,
            "gradient_l2_norm": float(np.linalg.norm(grad)),
            "gradient": grad.tolist() if grad.size < 50 else None,
        }
        if not args.no_check:
            block |= harness.check_point(
                likelihood.value,
                lambda x: likelihood.value_and_grad(x)[1],
                theta,
                forward,
                grad,
                skip,
            )
            block["h_half_check"] = gw.fd_status(
                harness.fd_directions(likelihood.value, theta, grad)
            )
            print(
                name,
                block["fd_sweep"]["status"],
                [d["class"] for d in block["fd_sweep"]["directions"]],
            )
        doc["points"][name] = block
    doc["elapsed_s"] = time.perf_counter() - start
    return doc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, default="library")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--points", type=int, choices=(1, 2), default=2)
    parser.add_argument("--slice", nargs=2, type=float, action="append", default=[])
    parser.add_argument("--no-check", action="store_true")
    parser.add_argument("script", type=Path)
    args, cell = parser.parse_known_args()

    from gradient import harness

    def replacement(f, params, **_ignored):
        doc = run(f, params, args)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(doc, indent=1) + "\n")
        print(f"  {args.out}  ({doc['elapsed_s']:.0f} s)")
        raise SystemExit(0)

    harness.measure = replacement
    script = args.script.resolve()
    sys.argv = [str(script), *cell, *([] if "--gradient" in cell else ["--gradient"])]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
