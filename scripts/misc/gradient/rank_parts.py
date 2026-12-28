"""
Which part of the ranked rectangular mesh makes the gradient check fail, with several galaxies?
==============================================================================================

The gradient check (same directions, steps and rule as ``gradient.json``) on the rectangular cells of the ``group``
and ``multi_galaxy`` datasets, with one part of the mesh replaced, in this process only::

    python scripts/misc/gradient/rank_parts.py --dataset group --variant library --out <file>.json

The ranked mesh turns a source coordinate into a mesh coordinate with a table. The table holds every ray in order. Its
value at a ray is the summed weight of the rays up to there, and between two rays it is a straight line.

``--variant``:

* ``library``: nothing changed.
* ``kernel``: the whole table is replaced by the smooth sum of ``RectangularRTUAdaptImage``.
* ``slot_weights``: each place in the order keeps the weight it has at the point being checked. The rays still sort
  and move freely, but two rays which swap no longer swap their weights.
* ``fixed_gaps``: each sub-pixel keeps the pair of neighbouring places it lies between, and follows the line through
  them also beyond the pair. The slope then does not change when a sub-pixel passes a ray.
* ``equal_weights``: every ray weighs the same, as in ``RectangularBilinearAdaptDensity``. Unlike the two before, this
  changes the likelihood at the point being checked.

Join variants with ``+``. ``slot_weights`` and ``fixed_gaps`` leave the value and the gradient at the point as they are.

``--point both`` checks both points and adds the point's name to the file's. The sweep starts at the finest step and
stops a direction once three steps in a row agree, because its class is then decided. ``--first-fail`` stops a point at
the first direction that fails, which decides the point. ``--jump HALF_WIDTH N`` finds the largest change between ``N``
even steps along the first direction and narrows it to 1e-10.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_MISC = Path(__file__).resolve().parents[1]
_ROOT = _MISC.parents[1]
for _path in (str(_ROOT), str(_MISC)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

VARIANTS = ("library", "kernel", "slot_weights", "fixed_gaps", "equal_weights")
DATASETS = ("group", "multi_galaxy")


def rank_transforms(points, weights, variant, reference, rectangular):
    """``create_transforms_rank`` (JAX, with weights) with the parts named in ``variant`` replaced, and what a later
    call needs to keep them (``order``, and ``gaps`` once the forward transform has run)."""
    from functools import partial

    import jax.numpy as jnp

    found = {}
    order = jnp.argsort(points, axis=0)
    table = jnp.take_along_axis(points, order, axis=0)
    found["order"] = order
    if "equal_weights" in variant:
        weights = jnp.full_like(weights, 1.0 / weights.shape[0])
    if reference is not None and "slot_weights" in variant:
        order = reference["order"]
    t = jnp.cumsum(
        jnp.take_along_axis(jnp.stack([weights, weights], axis=1), order, axis=0), axis=0
    )
    highest = table[-1:] + rectangular._RANK_CDF_TIE_TOLERANCE
    table = jnp.stack(
        [rectangular._tied_coordinates_shared_from(table[:, d], xp=jnp) for d in range(2)], axis=1
    )
    t = jnp.stack(
        [t[jnp.searchsorted(table[:, d], table[:, d], side="right") - 1, d] for d in range(2)],
        axis=1,
    )
    xs, ts = jnp.concatenate([table, highest]), jnp.concatenate([t, t[-1:]])

    def forward(q):
        gaps = jnp.stack([jnp.searchsorted(xs[:, d], q[:, d], side="right") for d in range(2)], 1)
        found["gaps"] = gaps
        if reference is None or "fixed_gaps" not in variant:
            return rectangular.forward_interp(xs, ts, q)
        gaps = reference["gaps"]
        high = jnp.clip(gaps, 1, xs.shape[0] - 1)
        x0, x1 = (jnp.take_along_axis(xs, k, axis=0) for k in (high - 1, high))
        t0, t1 = (jnp.take_along_axis(ts, k, axis=0) for k in (high - 1, high))
        line = t0 + (t1 - t0) * (q - x0) / (x1 - x0)
        return jnp.where(gaps == 0, 0.0, jnp.where(gaps == xs.shape[0], 1.0, line))

    return forward, partial(rectangular.reverse_interp, t, table), found


class Likelihood:
    """A likelihood as a function of its flat parameters, with parts of its ranked mesh replaced."""

    def __init__(self, f, params, variant: str):
        import jax
        from autoarray.inversion.mesh.interpolator import rectangular
        from jax.flatten_util import ravel_pytree

        self.theta, unravel = ravel_pytree(params)
        parts = variant.split("+")
        self.reference = None
        shipped = rectangular.create_transforms_rank
        state: dict = {}

        def patched(points, mesh_weight_map=None, xp=None):
            if not xp.__name__.startswith("jax") or parts == ["library"]:
                return shipped(points, mesh_weight_map=mesh_weight_map, xp=xp)
            forward, inverse, found = rank_transforms(
                points, mesh_weight_map, parts, state["reference"], rectangular
            )
            state["found"].append(found)
            return forward, inverse

        rectangular.create_transforms_rank = patched

        def with_parts(theta, reference):
            state["reference"], state["found"] = reference, []
            value = f(unravel(theta))
            kept = next((d for d in state["found"] if "gaps" in d), {})
            state["reference"], state["found"] = None, []
            return value, kept

        self._trace = jax.jit(lambda theta: with_parts(theta, None))
        self._forward = jax.jit(lambda theta, reference: with_parts(theta, reference)[0])
        self._value_and_grad = jax.jit(jax.value_and_grad(self._forward))

    def anchor(self, theta) -> None:
        import jax.numpy as jnp

        self.reference = self._trace(jnp.asarray(theta))[1] or None

    def value(self, theta) -> float:
        import jax.numpy as jnp

        return float(self._forward(jnp.asarray(theta), self.reference))

    def value_and_grad(self, theta):
        import jax.numpy as jnp
        import numpy as np

        value, grad = self._value_and_grad(jnp.asarray(theta), self.reference)
        return float(value), np.asarray(grad, dtype=np.float64)


def sweep(value, theta, v, analytic: float) -> dict:
    """One direction of the check's step sweep, finest step first, until its class is decided."""
    import numpy as np

    from gradient.harness import gw

    rows = {}
    for h in reversed(gw.SWEEP_STEPS):
        plus, minus = value(theta + h * v), value(theta - h * v)
        rows[h] = {"step": h, "plus": plus, "minus": minus, "central": (plus - minus) / (2 * h)}
        centrals = [rows[s]["central"] if s in rows else np.nan for s in gw.SWEEP_STEPS]
        found = gw.sweep_class(analytic, centrals)
        if found == "agree":
            break
    steps = [
        row | {"error": gw.fd_relative_error(row["central"], analytic)}
        for _, row in sorted(rows.items(), reverse=True)
    ]
    return {"analytic": analytic, "class": found, "steps": steps}


def largest_jump(value, theta, v, half_width: float, n: int, width: float = 1e-10) -> dict:
    """The largest change beyond the trend between ``n`` even steps along ``v``, narrowed to two models ``width``
    apart: what is left of it there is a jump, not a slope."""
    import numpy as np

    ts = np.linspace(-half_width, half_width, n)
    values = np.array([value(theta + t * v) for t in ts])
    changes = np.diff(values)
    trend = float(np.median(changes)) / (ts[1] - ts[0])
    k = int(np.argmax(np.abs(changes - np.median(changes))))
    low, high, f_low, f_high = ts[k], ts[k + 1], values[k], values[k + 1]
    history = [{"width": float(high - low), "change": float(f_high - f_low)}]
    while high - low > width:
        middle = (low + high) / 2
        f_middle = value(theta + middle * v)
        half = trend * (high - low) / 2
        if abs(f_middle - f_low - half) >= abs(f_high - f_middle - half):
            high, f_high = middle, f_middle
        else:
            low, f_low = middle, f_middle
        history.append({"width": float(high - low), "change": float(f_high - f_low)})
    return {
        "values": values.tolist(),
        "largest_unusual_change": float(np.max(np.abs(changes - np.median(changes)))),
        "t": float(low),
        "narrowed": history,
    }


#: Places per axis at which the kernel sum is taken, and the smallest number of coordinates worth it.
KERNEL_KNOTS, KERNEL_KNOTS_FROM = 2048, 10_000


def kernel_sum(q, points, w, h, block_size):
    """The library's kernel sum. For many coordinates ``q`` it is taken at evenly spaced places with its slope, and a
    cubic between two places gives it at ``q`` (within about 1e-9 of the sum). Summing at every ``q`` takes minutes per
    gradient and tens of GB on these datasets. Outside the rays the mesh coordinate is 0 or 1 whatever the sum is."""
    import jax
    import jax.numpy as jnp
    from autoarray.inversion.mesh.interpolator import rectangular

    @jax.checkpoint
    def block(places):
        t = (places[:, None, :] - points[None, :, :]) / h[None, None, :]
        weights = w[None, :, None]
        density = jnp.exp(-0.5 * t**2) / jnp.sqrt(2.0 * jnp.pi) / h[None, None, :]
        return jnp.sum(weights * rectangular._norm_cdf(t, jnp), 1), jnp.sum(weights * density, 1)

    if q.shape[0] < KERNEL_KNOTS_FROM:
        return block(q)[0]
    low, high = points.min(axis=0), points.max(axis=0)
    step = (high - low) / (KERNEL_KNOTS - 1)
    places = low + jnp.arange(KERNEL_KNOTS)[:, None] * step
    value, slope = jax.lax.map(block, places.reshape(-1, 256, 2))
    value, slope = value.reshape(-1, 2), slope.reshape(-1, 2) * step
    x = (jnp.clip(q, low, high) - low) / step
    k = jnp.clip(jnp.floor(jax.lax.stop_gradient(x)).astype(int), 0, KERNEL_KNOTS - 2)
    x = x - k
    v0, v1, s0, s1 = (
        jnp.take_along_axis(a, i, axis=0)
        for a, i in ((value, k), (value, k + 1), (slope, k), (slope, k + 1))
    )
    y = 1.0 - x
    return v0 * y**2 * (1 + 2 * x) + v1 * x**2 * (3 - 2 * x) + s0 * x * y**2 - s1 * x**2 * y


def use_kernel_mesh() -> None:
    """Build ``RectangularRTUAdaptImage``, with :func:`kernel_sum`, where the cell asks for the ranked mesh."""
    import autolens as al
    from autoarray.inversion.mesh.interpolator import rectangular

    rectangular._kernel_cdf_blocked = kernel_sum
    al.mesh.RectangularBilinearAdaptImage = al.mesh.RectangularRTUAdaptImage


def recompute_curvature_blocks() -> None:
    """Make the reverse pass compute each block of the sparse curvature matrix again instead of storing it. The
    gradient of the group cell needs 8 GB otherwise, 6 GB of it for these blocks. No value changes."""
    import jax
    from autoarray.inversion.inversion.imaging import inversion_imaging_util

    shipped, loop = inversion_imaging_util.curvature_blocks_from, jax.lax.fori_loop

    def patched(**kwargs):
        jax.lax.fori_loop = lambda low, high, body, start: loop(
            low, high, jax.checkpoint(body), start
        )
        try:
            return shipped(**kwargs)
        finally:
            jax.lax.fori_loop = loop

    inversion_imaging_util.curvature_blocks_from = patched


def build(dataset_type: str):
    """The cell's own fused likelihood and its flat leaves, as ``gradient_breakdown.py`` gives them to the check."""
    import jax
    from autofit.jax import register_model
    from cell_builders import galaxy_group as gg
    from likelihood_breakdown import galaxy_group_standard as driver

    cell = gg.standard_cell(
        dataset_type,
        "rectangular",
        root=_ROOT,
        sparse=128,
        memo="off",
        n_instances=1,
        use_mixed_precision=False,
    )
    instance = cell["instances"][0]
    register_model(cell["model"])
    leaves, treedef = driver._flat_params(instance)
    analysis = driver._analysis(cell, instance, use_jax=True)
    mesh = type(instance.galaxies.source.pixelization.mesh).__name__
    size = int(cell["dataset"].data.shape[0])

    def f(params):
        return analysis.log_likelihood_function(
            instance=jax.tree_util.tree_unflatten(treedef, params)
        )

    return f, leaves, {"mesh": mesh, "rays": size}


def check(args, likelihood: Likelihood, theta, doc: dict, out: Path) -> dict:
    """The runs asked for at the point ``theta``, written to ``out`` as they finish."""
    import resource

    import numpy as np

    from gradient import harness

    start = time.perf_counter()

    def save():
        doc["elapsed_s"] = time.perf_counter() - start
        doc["peak_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(doc, indent=1) + "\n")

    likelihood.anchor(theta)
    doc["log_likelihood"] = likelihood.value(theta)
    if args.no_check:
        since = time.perf_counter()
        likelihood.value(theta)
        doc["forward_s"] = time.perf_counter() - since
    save()
    directions = list(harness.unit_directions(theta, harness.gw.FD_SEED))
    if args.jump:
        half_width, n = args.jump
        doc["jump"] = largest_jump(likelihood.value, theta, directions[0], half_width, int(n))
        save()
    if not args.no_check:
        value, grad = likelihood.value_and_grad(theta)
        doc["value_with_gradient"] = value
        doc["gradient_l2_norm"] = float(np.linalg.norm(grad))
        doc["directions"] = []
        for v in directions:
            doc["directions"].append(sweep(likelihood.value, theta, v, float(grad @ v)))
            save()
            if args.first_fail and doc["directions"][-1]["class"] != "agree":
                break
        doc["status"] = harness.gw.sweep_status([d["class"] for d in doc["directions"]])
    save()
    return doc


def run(args) -> None:
    import numpy as np

    from gradient import harness

    if "kernel" in args.variant.split("+"):
        use_kernel_mesh()
    recompute_curvature_blocks()
    f, leaves, facts = build(args.dataset)
    likelihood = Likelihood(f, leaves, args.variant)
    first = np.asarray(likelihood.theta, dtype=np.float64)
    for point in ("first", "ordinary") if args.point == "both" else (args.point,):
        theta = first if point == "first" else harness.ordinary_theta(first)
        doc = {"dataset": args.dataset, "variant": args.variant, "point": point, **facts}
        out = args.out.with_stem(f"{args.out.stem}_{point}") if args.point == "both" else args.out
        doc = check(args, likelihood, theta, doc, out)
        classes = [d["class"] for d in doc.get("directions", [])]
        cost = f"{doc['elapsed_s']:.0f} s, {doc['peak_gb']:.1f} GB"
        print(args.dataset, args.variant, point, doc.get("status"), classes, cost, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--variant", default="library", help="+".join(VARIANTS))
    parser.add_argument("--point", choices=("first", "ordinary", "both"), default="first")
    parser.add_argument("--jump", nargs=2, type=float, metavar=("HALF_WIDTH", "N"))
    parser.add_argument("--first-fail", action="store_true")
    parser.add_argument("--no-check", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if unknown := set(args.variant.split("+")) - set(VARIANTS):
        parser.error(f"unknown variant {unknown}")
    run(args)


if __name__ == "__main__":
    main()
