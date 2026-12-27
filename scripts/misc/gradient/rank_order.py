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
* ``fixed_counts``: the adaptive regularization divides each mesh pixel's signal by the number of rays that touch the
  pixel. That number is kept as it is at the point being checked.
* ``weight_counts``: the adaptive regularization divides by the summed weights of those rays, not by their number.
  It replaces the library's count everywhere, so ``--pin`` then finds the largest step with it in place.
* ``smooth_weights``: a ray's share of its four mesh pixels follows a smooth step, not a straight line, so its slope
  does not change suddenly when the ray crosses into the next pixel.
* ``tight_solver``: the positive-only solver stops at a hundredth of its usual tolerance.

Join variants with ``+``. Other options:

* ``--mesh`` gives the cell any of the library's five rectangular meshes, whatever its preset asks for.
* ``--near-truth`` starts from the lens the data were simulated with, moved by 0.2 prior widths times a normal draw
  (seed 0), so that it sits on no grid point.
* ``--slice HALF_WIDTH N`` records the log likelihood on ``N`` even steps along the first direction. Between
  consecutive models it counts the rays that changed place in the order (``moved``) and the mesh pixels touched by
  another number of rays (``recounted``).
* ``--pin HALF_WIDTH N`` finds the library's largest step on such a slice, narrows it to two models 1e-9 apart, and
  gives the difference between those two models with the variant.
* ``--points 1`` skips the check's second point.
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

VARIANTS = (
    "library",
    "fixed_order",
    "fixed_mesh",
    "fixed_counts",
    "weight_counts",
    "smooth_weights",
    "tight_solver",
)
MESHES = {
    "rtu_image": "RectangularRTUAdaptImage",
    "rtu_density": "RectangularRTUAdaptDensity",
    "bilinear_image": "RectangularBilinearAdaptImage",
    "bilinear_density": "RectangularBilinearAdaptDensity",
    "uniform": "RectangularUniform",
}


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


def smooth_weights(weights, xp):
    """The bilinear weights ``[tl, tr, bl, br]`` with each axis' straight line replaced by ``t^2 (3 - 2 t)``."""
    row, col = weights[:, 0] + weights[:, 1], weights[:, 1] + weights[:, 3]
    row, col = (t * t * (3.0 - 2.0 * t) for t in (row, col))
    return xp.stack([row * (1 - col), row * col, (1 - row) * (1 - col), (1 - row) * col], axis=1)


def near_truth(params):
    """``params`` with the simulated lens and shear, each moved by 0.2 prior widths times a normal draw."""
    import copy

    import jax.numpy as jnp
    import numpy as np

    moved = copy.deepcopy(params)
    draw = 0.2 * np.random.default_rng(0).normal(size=7)
    mass, shear = moved.galaxies.lens.mass, moved.fields.shear
    mass.centre = tuple(jnp.asarray(0.005 * d) for d in draw[:2])
    mass.einstein_radius = jnp.asarray(1.6 + 0.05 * draw[2])
    mass.ell_comps = tuple(jnp.asarray(e + 0.01 * d) for e, d in zip((1.0 / 19.0, 0.0), draw[3:5]))
    shear.gamma_1, shear.gamma_2 = (jnp.asarray(0.05 + 0.005 * d) for d in draw[5:])
    return moved


def use_mesh(name: str) -> None:
    """Make a standard-size cell build the mesh ``name`` of :data:`MESHES`.

    The cell always asks for ``RectangularBilinearAdaptImage`` with two free weight parameters, whatever
    ``--rect-mesh`` says. A mesh without them takes them and ignores them, so every mesh has the same parameters
    and is checked along the same directions."""
    import autolens as al

    mesh = getattr(al.mesh, MESHES[name])
    if not name.endswith("_image"):

        class WithUnusedWeights(mesh):
            def __init__(
                self, shape=(30, 30), weight_power: float = 1.0, weight_floor: float = 0.0
            ):
                super().__init__(shape=shape)
                self.weight_power, self.weight_floor = weight_power, weight_floor

        WithUnusedWeights.__name__ = mesh.__name__
        WithUnusedWeights.__module__ = al.mesh.RectangularBilinearAdaptImage.__module__
        mesh = WithUnusedWeights
    al.mesh.RectangularBilinearAdaptImage = mesh


def swaps_between(first, second) -> int:
    """How many rays, over both axes, sit at another place in the order in ``second`` than in ``first``."""
    import numpy as np

    return int(sum((np.argsort(a) != np.argsort(b)).sum() for a, b in zip(first.T, second.T)))


class Likelihood:
    """The cell's likelihood as a function of its flat parameters, with one rank-mesh variant."""

    def __init__(self, f, params, variant: str):
        import jax
        from autoarray.inversion.mappers import mapper_util
        from autoarray.inversion.mesh.interpolator import rectangular
        from jax.flatten_util import ravel_pytree

        self.theta, unravel = ravel_pytree(params)
        variant = variant.split("+")
        self.reference = None
        self.seen: list = []
        self.used = None
        name = "create_transforms" if self._is_kernel(params) else "create_transforms_rank"
        shipped = getattr(rectangular, name)

        def patched(points, *args, xp, **kwargs):
            if not xp.__name__.startswith("jax"):
                return shipped(points, *args, xp=xp, **kwargs)
            self.seen.append(points)
            if self.used is not None and "fixed_mesh" in variant:
                return shipped(self.used["points"], *args, xp=xp, **kwargs)
            if self.used is None or "fixed_order" not in variant:
                return shipped(points, *args, xp=xp, **kwargs)
            return transforms_in_order(
                points,
                xp.argsort(self.used["points"], axis=0),
                kwargs.get("mesh_weight_map"),
                rectangular._RANK_CDF_TIE_TOLERANCE,
                rectangular,
            )

        setattr(rectangular, name, patched)
        shipped_sums = mapper_util._pixel_signal_sums_jax

        def patched_sums(**kwargs):
            signals, counts = shipped_sums(**kwargs)
            self.counts, self.signals = counts, signals
            if self.used is not None and "fixed_counts" in variant:
                return signals, self.used["counts"]
            if "weight_counts" in variant:
                import jax.numpy as jnp

                ones = jnp.ones_like(kwargs["adapt_data"])
                return signals, shipped_sums(**{**kwargs, "adapt_data": ones})[0]
            return signals, counts

        mapper_util._pixel_signal_sums_jax = patched_sums
        self.has_points = not type(params.galaxies.source.pixelization.mesh).__name__.endswith(
            "Uniform"
        )
        if "tight_solver" in variant:
            from autoarray.util import jax_nnls
            from jaxnnls.pdip import EPSILON

            shipped_solve = jax_nnls.solve_nnls

            def tight(Q, q, solver_tol=None, **kwargs):
                usual = Q.shape[0] * EPSILON if solver_tol is None else solver_tol
                return shipped_solve(Q, q, solver_tol=0.01 * usual, **kwargs)

            jax_nnls.solve_nnls = tight
        if "smooth_weights" in variant:
            mappings = "adaptive_rectangular_mappings_weights_via_interpolation_from"
            straight = getattr(rectangular, mappings)

            def smoothed(*args, xp, **kwargs):
                indices, weights = straight(*args, xp=xp, **kwargs)
                return indices, smooth_weights(weights, xp)

            setattr(rectangular, mappings, smoothed)

        def with_points(theta, reference):
            self.seen, self.counts, self.used = [], None, reference
            value = f(unravel(theta))
            points = self.seen[0] if self.has_points else theta[:0].reshape(0, 2)
            counts = theta[:0] if self.counts is None else self.counts
            signals = theta[:0] if self.counts is None else self.signals
            self.seen, self.counts, self.signals, self.used = [], None, None, None
            return value, {"points": points, "counts": counts, "signals": signals}

        self._trace = jax.jit(lambda theta: with_points(theta, None))
        self._forward = jax.jit(with_points)
        self._value_and_grad = jax.jit(jax.value_and_grad(with_points, has_aux=True))

    @staticmethod
    def _is_kernel(params) -> bool:
        return type(params.galaxies.source.pixelization.mesh).__name__.startswith("RectangularRTU")

    def anchor(self, theta) -> None:
        """Take the rays of ``theta`` as the ones whose order, mesh or counts are kept."""
        import jax.numpy as jnp

        self.reference = self._trace(jnp.asarray(theta))[1]

    def value_and_rays(self, theta):
        import jax
        import jax.numpy as jnp
        import numpy as np

        value, rays = self._forward(jnp.asarray(theta), self.reference)
        return float(value), jax.tree_util.tree_map(np.asarray, rays)

    def value(self, theta) -> float:
        return self.value_and_rays(theta)[0]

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
        value, rays = likelihood.value_and_rays(theta + t * v)
        rows.append(
            {
                "t": float(t),
                "f": value,
                "moved": None if last is None else swaps_between(last["points"], rays["points"]),
                "recounted": None
                if last is None
                else int((last["counts"] != rays["counts"]).sum()),
            }
        )
        last = rays
    return rows


def pin_step(
    likelihood: Likelihood, theta, v, half_width: float, n: int, width: float = 1e-9
) -> dict:
    """Where the library's log likelihood steps most along ``v``, narrowed to two models ``width`` apart, and the
    difference between the same two models with the variant."""
    import jax.numpy as jnp
    import numpy as np

    def library(t):
        value, rays = likelihood._trace(jnp.asarray(theta + t * v))
        return float(value), rays

    ts = np.linspace(-half_width, half_width, n)
    values = [library(t)[0] for t in ts]
    changes = np.diff(values)
    trend = float(np.median(changes)) / (ts[1] - ts[0])
    k = int(np.argmax(np.abs(changes - np.median(changes))))
    low, high, f_low, f_high = ts[k], ts[k + 1], values[k], values[k + 1]
    while high - low > width:
        middle = (low + high) / 2
        f_middle, _ = library(middle)
        left, right = f_middle - f_low, f_high - f_middle
        half = trend * (high - low) / 2
        if abs(left - half) >= abs(right - half):
            high, f_high = middle, f_middle
        else:
            low, f_low = middle, f_middle
    rays = [library(t)[1] for t in (low, high)]
    before, after = (np.asarray(r["counts"]) for r in rays)
    means = [np.asarray(r["signals"]) / np.maximum(np.asarray(r["counts"]), 1.0) for r in rays]
    changed = np.flatnonzero(before != after)
    return {
        "t": float(low),
        "width": float(high - low),
        "library": f_high - f_low,
        "variant": likelihood.value(theta + high * v) - likelihood.value(theta + low * v),
        "rays_moved": swaps_between(*(np.asarray(r["points"]) for r in rays)),
        "brightest_pixel": [int(np.argmax(m)) for m in means],
        "recounted": [
            {
                "pixel": int(p),
                "rays": [int(before[p]), int(after[p])],
                "share_of_brightest": [float(m[p] / m.max()) for m in means],
            }
            for p in changed
        ],
    }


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
    if args.near_truth:
        params = near_truth(params)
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
            doc["mesh"] = type(params.galaxies.source.pixelization.mesh).__name__
            doc["start"] = "near truth" if args.near_truth else "iid draw 0"
            doc["rays"] = int(likelihood.value_and_rays(theta)[1]["points"].shape[0])
            doc["forward_s"] = _median_s(lambda: likelihood.value(first))
            doc["value_and_grad_s"] = _median_s(lambda: likelihood.value_and_grad(first), 3)
            directions = list(harness.unit_directions(theta, gw.FD_SEED))
            doc["slices"] = [
                {"half_width": w, "rows": slice_along(likelihood, theta, directions[0], w, int(n))}
                for w, n in args.slice
            ]
        if name == "first" and args.pin:
            half_width, count = args.pin
            v = next(harness.unit_directions(theta, gw.FD_SEED))
            doc["pinned_step"] = pin_step(likelihood, theta, v, half_width, int(count))
            print(json.dumps(doc["pinned_step"], indent=1))
        block = {
            "log_likelihood": forward,
            "gradient_l2_norm": float(np.linalg.norm(grad)),
            "gradient": grad.tolist() if grad.size < 50 else None,
        }
        if args.sweep_only:
            found = harness.fd_sweep_directions(likelihood.value, theta, grad)
            status = gw.sweep_status([d["class"] for d in found])
            block["fd_sweep"] = {"status": status, "directions": found}
        elif not args.no_check:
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
        if "fd_sweep" in block:
            classes = [d["class"] for d in block["fd_sweep"]["directions"]]
            print(name, block["fd_sweep"]["status"], classes)
        doc["points"][name] = block
    doc["elapsed_s"] = time.perf_counter() - start
    return doc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", default="library", help="+".join(VARIANTS))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--points", type=int, choices=(1, 2), default=2)
    parser.add_argument("--slice", nargs=2, type=float, action="append", default=[])
    parser.add_argument("--pin", nargs=2, type=float, metavar=("HALF_WIDTH", "N"))
    parser.add_argument("--sweep-only", action="store_true", help="the pass or fail, no causes")
    parser.add_argument("--no-check", action="store_true")
    parser.add_argument("--mesh", choices=tuple(MESHES))
    parser.add_argument("--near-truth", action="store_true")
    parser.add_argument("script", type=Path)
    args, cell = parser.parse_known_args()
    if unknown := set(args.variant.split("+")) - set(VARIANTS):
        parser.error(f"unknown variant {unknown}")

    from gradient import harness

    def replacement(f, params, **_ignored):
        doc = run(f, params, args)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(doc, indent=1) + "\n")
        print(f"  {args.out}  ({doc['elapsed_s']:.0f} s)")
        raise SystemExit(0)

    harness.measure = replacement
    if args.mesh:
        sys.path.insert(0, str(_MISC.parents[1]))
        use_mesh(args.mesh)
    script = args.script.resolve()
    sys.argv = [str(script), *cell, *([] if "--gradient" in cell else ["--gradient"])]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
