"""Shared measurement helpers for the cluster solver-grid check (task cluster-solver-grid-default).

Kept out of the repo on purpose; the user-facing script is
autolens_workspace/scripts/cluster/solver_grid_check.py.
"""

import json
import os
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

import autolens as al

SCALES = (1.0, 0.5, 0.25, 0.2, 0.1)
REF_SCALE = 0.1
REF_TOL = 0.01


def make_solver(scale, field, precision, mag_threshold, origin=(0.0, 0.0), use_jax=False):
    n = int(round(field / scale))
    grid = al.Grid2D.uniform(shape_native=(n, n), pixel_scales=scale, origin=origin)
    return al.PointSolver.for_grid(
        grid=grid,
        pixel_scale_precision=precision,
        magnification_threshold=mag_threshold,
        use_jax=use_jax,
    ), n


def solved_centre(dataset, tracer):
    fit = al.FitPointDataset(
        dataset=dataset,
        tracer=tracer,
        solver=None,
        fit_positions_cls=al.FitPositionsSourceSolved,
    )
    return tuple(float(v) for v in fit.positions.source_plane_coordinate)


def traced_centroid(dataset, tracer):
    pos = al.Grid2DIrregular(np.atleast_2d(np.asarray(dataset.positions)))
    idx = tracer.plane_index_via_redshift_from(redshift=dataset.redshift)
    traced = np.asarray(tracer.traced_grid_2d_list_from(grid=pos)[idx])
    return tuple(float(v) for v in traced.mean(axis=0))


def solve_np(solver, tracer, centre, redshift):
    out = solver.solve(
        tracer=tracer, source_plane_coordinate=centre, plane_redshift=float(redshift)
    )
    out = np.atleast_2d(np.asarray(out, dtype=float))
    if out.size == 0:
        return np.zeros((0, 2))
    return out[np.all(np.isfinite(out), axis=1)]


def observed_recovery(observed, noise, predicted, factor=3.0):
    """Hungarian-match observed to predicted; return (n_recovered, per-image separations)."""
    observed = np.atleast_2d(observed)
    seps = np.full(len(observed), np.inf)
    if len(predicted):
        d = np.linalg.norm(observed[:, None, :] - predicted[None, :, :], axis=-1)
        rows, cols = linear_sum_assignment(d)
        seps[rows] = d[rows, cols]
    ok = seps <= factor * np.asarray(noise)
    return int(ok.sum()), seps, ok


def reference_match(trial, reference, tol=REF_TOL):
    """Images of the reference not found by the trial (misses), and trial images not in the reference (extras)."""
    def unmatched(a, b):
        if len(a) == 0:
            return 0
        if len(b) == 0:
            return len(a)
        d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
        return int((d.min(axis=1) > tol).sum())

    return unmatched(reference, trial), unmatched(trial, reference)


def time_jax(tracer, centre, redshift, scale, field, precision, mag_threshold,
             origin=(0.0, 0.0), n_warm=5, n_calls=50):
    """JAX FP64 synchronised warm median (ms) of one solve, tracer passed as a pytree argument."""
    import jax
    import jax.numpy as jnp

    from autolens.jax import register_tracer_classes

    register_tracer_classes(tracer)
    solver, _ = make_solver(scale, field, precision, mag_threshold, origin, use_jax=True)
    z = float(redshift)

    @jax.jit
    def f(tr, beta):
        out = solver.solve(tracer=tr, source_plane_coordinate=(beta[0], beta[1]),
                           plane_redshift=z)
        return jnp.asarray(out.array if hasattr(out, "array") else out)

    beta = jnp.asarray(centre, dtype=jnp.float64)
    mode = "tracer as pytree argument"
    arg = tracer
    t0 = time.perf_counter()
    try:
        jax.block_until_ready(f(tracer, beta))
    except TypeError:
        # tracer carries a non-array leaf (e.g. a JSON-loaded label): close over it instead
        mode = "tracer closed over (constant)"
        tr0 = tracer

        @jax.jit
        def g(_, beta):
            out = solver.solve(tracer=tr0, source_plane_coordinate=(beta[0], beta[1]), plane_redshift=z)
            return jnp.asarray(out.array if hasattr(out, "array") else out)

        f, arg = g, None
        t0 = time.perf_counter()
        jax.block_until_ready(f(None, beta))
    compile_s = time.perf_counter() - t0
    for _ in range(n_warm):
        jax.block_until_ready(f(arg, beta))
    times = []
    for _ in range(n_calls):
        t = time.perf_counter()
        jax.block_until_ready(f(arg, beta))
        times.append(time.perf_counter() - t)
    res = np.asarray(f(arg, beta))
    res = res[np.all(np.isfinite(res), axis=1)]
    return dict(median_ms=1e3 * float(np.median(times)),
                p10_ms=1e3 * float(np.percentile(times, 10)),
                p90_ms=1e3 * float(np.percentile(times, 90)),
                compile_s=compile_s, mode=mode, n_calls=n_calls, n_images=int(len(res)), images=res)


def time_np(solver, tracer, centre, redshift, n_warm=1, n_calls=5):
    for _ in range(n_warm):
        solve_np(solver, tracer, centre, redshift)
    times = []
    for _ in range(n_calls):
        t = time.perf_counter()
        solve_np(solver, tracer, centre, redshift)
        times.append(time.perf_counter() - t)
    return dict(median_ms=1e3 * float(np.median(times)), n_calls=n_calls)


def recovery_table(families, tracer, field, precision, mag_threshold, origin=(0.0, 0.0),
                   scales=SCALES, log=print, ref_scale=REF_SCALE, extra=(), dump_path=None, cache=True):
    """extra: [(scale, precision)] additional solves stored under key f"{scale}@{precision}"."""
    """families: list of dict(name, observed, noise, centre, redshift). Returns nested results."""
    results = {}
    solvers = {s: make_solver(s, field, precision, mag_threshold, origin) for s in scales}
    solve_tracer = CachedLensPlaneTracer(tracer) if cache else tracer
    for fam in families:
        per = {}
        for s in scales:
            solver, n = solvers[s]
            t = time.perf_counter()
            pred = solve_np(solver, solve_tracer, fam["centre"], fam["redshift"])
            dt = time.perf_counter() - t
            nrec, seps, ok = observed_recovery(fam["observed"], fam["noise"], pred)
            per[s] = dict(shape=n, n_pred=len(pred), n_rec=nrec, n_obs=len(fam["observed"]),
                          seps=[float(x) for x in seps], ok=[bool(x) for x in ok],
                          pred=pred.tolist(), np_solve_s=dt)
        for s, prec in extra:
            solver, n = make_solver(s, field, prec, mag_threshold, origin)
            pred = solve_np(solver, tracer, fam["centre"], fam["redshift"])
            nrec, seps, ok = observed_recovery(fam["observed"], fam["noise"], pred)
            per[f"{s}@{prec}"] = dict(shape=n, n_pred=len(pred), n_rec=nrec, n_obs=len(fam["observed"]),
                                      seps=[float(x) for x in seps], ok=[bool(x) for x in ok], pred=pred.tolist())
        ref = np.asarray(per[ref_scale]["pred"]).reshape(-1, 2)
        for s in list(scales) + [f"{a}@{b}" for a, b in extra]:
            miss, n_extra = reference_match(np.asarray(per[s]["pred"]).reshape(-1, 2), ref)
            per[s]["ref_miss"], per[s]["ref_extra"] = miss, n_extra
        results[fam["name"]] = per
        log(f"  {fam['name']}: " + " | ".join(
            f"{s}: {per[s]['n_rec']}/{per[s]['n_obs']} pred={per[s]['n_pred']} "
            f"miss={per[s]['ref_miss']} extra={per[s]['ref_extra']}" for s in scales), flush=True)
        if dump_path:
            dump(dump_path, results)
    return results


def summarise(results, scales=SCALES, ref_scale=REF_SCALE):
    rows = {}
    for s in scales:
        rec = sum(r[s]["n_rec"] for r in results.values())
        obs = sum(r[s]["n_obs"] for r in results.values())
        fam_pass = sum(r[s]["n_rec"] == r[s]["n_obs"] for r in results.values())
        ref_pass = sum(r[s]["ref_miss"] == 0 for r in results.values())
        # observed images the reference recovers but this scale does not (grid misses)
        grid_miss = sum(
            sum(1 for a, b in zip(r[s]["ok"], r[ref_scale]["ok"]) if b and not a)
            for r in results.values())
        model_miss = sum(sum(1 for b in r[ref_scale]["ok"] if not b) for r in results.values())
        rows[s] = dict(rec=rec, obs=obs, fam_pass=fam_pass, n_fam=len(results),
                       ref_pass=ref_pass, grid_miss=grid_miss, model_miss=model_miss,
                       ref_extra=sum(r[s]["ref_extra"] for r in results.values()),
                       ref_miss=sum(r[s]["ref_miss"] for r in results.values()))
    return rows


def dump(path, obj):
    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        raise TypeError(type(o))
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=conv)


def progress(msg):
    p = os.environ.get("GRID_PROGRESS")
    line = f"- {time.strftime('%H:%M')} {msg}"
    print(line, flush=True)
    if p:
        with open(p, "a") as f:
            f.write(line + "\n")


class CachedLensPlaneTracer:
    """Tracer proxy that caches image-plane -> plane-j deflections of large grids (the solver's step-0 lattice).

    Exact for a single lens plane: deflection_j(theta) = (beta_j / beta_last) * deflection_last(theta), and
    beta_j / beta_last is read from the real tracer at a probe point. Everything else delegates to the tracer.
    """

    def __init__(self, tracer, min_size=20000):
        import autogalaxy as ag

        self._t = tracer
        zs = {float(g.redshift) for g in tracer.galaxies if g.has(cls=ag.mp.MassProfile)}
        if len(zs) != 1:
            raise ValueError(f"cache needs a single lens plane, got {zs}")
        self._min = min_size
        self._cache = {}
        self._ratio = {}
        self._last = len(tracer.planes) - 1

    def __getattr__(self, name):
        return getattr(self._t, name)

    def _ratio_for(self, j):
        if j not in self._ratio:
            probe = al.Grid2DIrregular([(3.1, 2.7), (-5.3, 7.9)])
            a = np.asarray(self._t.deflections_between_planes_from(grid=probe, plane_i=0, plane_j=j))
            b = np.asarray(self._t.deflections_between_planes_from(grid=probe, plane_i=0, plane_j=self._last))
            r = a / b
            assert np.allclose(r, r.flat[0], rtol=1e-10), r
            self._ratio[j] = float(r.flat[0])
        return self._ratio[j]

    def deflections_between_planes_from(self, grid, xp=np, plane_i=0, plane_j=-1):
        arr = np.asarray(grid)
        if xp is not np or plane_i != 0 or arr.shape[0] < self._min:
            return self._t.deflections_between_planes_from(grid=grid, xp=xp, plane_i=plane_i, plane_j=plane_j)
        j = plane_j % len(self._t.planes)
        key = (arr.shape, hash(arr.tobytes()))
        if key not in self._cache:
            self._cache[key] = self._t.deflections_between_planes_from(grid=grid, xp=xp, plane_i=0, plane_j=self._last)
        return self._cache[key] * self._ratio_for(j)
