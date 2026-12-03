# RESEARCH PROTOTYPE (point_solver_robust, 2026-11-28 to 2026-12-03), not library code: kept because it is the
# code the evidence in results/cluster/image_plane/point_solver/ was produced with. The library version is
# al.CertifiedPointSolver (PyAutoLens#909). See scripts/cluster/image_plane/point_solver/README.md.
"""One configurable hierarchical triangle solver (NumPy), built on the library's triangle containers.

The loop is the library's ``AbstractSolver.steps`` with pluggable parts:

- keep rule (A0 ``strict``, A1 ``fraction``, or any callable registered with ``register_keep``):
  ``keep(traced (N,3,2), image (N,3,2), beta_s (2,), step, ctx) -> bool (N,)``;
- tolerance schedule: the configured rule for steps < ``n_tol_steps`` (None = every step), then strict;
- padding (B0/B1): ``neighbor_degree`` rings of edge neighbours;
- sticky retention (B2): a triangle kept at step k stays in the search set (its footprint,
  subdivided) for ``retain`` further steps even if its children fail;
- finishing: ``D0`` (library: centroids + magnification and residual filters) or ``D1``
  (Newton polish with the finite-difference Jacobian, de-duplicate at 1e-4", |mu| > threshold).

With keep=strict, neighbor_degree=1, retain=0, finishing=D0 it is ``al.PointSolver`` (NumPy)
exactly: it calls the library's ``_initial_triangles``, ``_plane_triangles`` and filters, and the
strict rule is the library's own ``Point.mask``. ``python solver_proto.py --test`` checks this.

Further keep rules live in their own files and call ``register_keep(name, factory)`` where
``factory(config) -> keep callable``; the loop is never edited for a new rule.
"""

from __future__ import annotations

import sys as _sys  # noqa: E402  (autolens_profiling: the harness folder holds _paths.py)

_sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import _paths  # noqa: E402,F401  (harness, prototype/ and _oracle on sys.path)

import functools
import time
from dataclasses import dataclass, field, asdict
from typing import Callable

import numpy as np

import autolens as al
from autoarray.structures.triangles.coordinate_array_np import CoordinateArrayTrianglesNp
from autoarray.structures.triangles.shape import Point

NEWTON_TOL = 1e-10
NEWTON_MAX_ITER = 30
NEWTON_MAX_STEP = 0.05
D1_DEDUP = 1e-4


# ----------------------------------------------------------------------------- geometry
def inside_mask(tri: np.ndarray, p) -> np.ndarray:
    """tri (N,3,2), p (2,) -> bool (N,): closed barycentric point-in-triangle."""
    p = np.asarray(p, float)
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    v0, v1, v2 = c - a, b - a, p[None] - a
    d00 = (v0 * v0).sum(1)
    d01 = (v0 * v1).sum(1)
    d02 = (v0 * v2).sum(1)
    d11 = (v1 * v1).sum(1)
    d12 = (v1 * v2).sum(1)
    den = d00 * d11 - d01 * d01
    den = np.where(den == 0, 1e-300, den)
    u = (d11 * d02 - d01 * d12) / den
    v = (d00 * d12 - d01 * d02) / den
    return (u >= 0) & (v >= 0) & (u + v <= 1)


def tri_distance(tri: np.ndarray, p) -> np.ndarray:
    """Distance from p to each triangle (N,3,2); 0 inside."""
    p = np.asarray(p, float)

    def seg(a, b):
        ab = b - a
        t = np.clip(((p[None] - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-300), 0, 1)
        return np.linalg.norm(p[None] - (a + t[:, None] * ab), axis=1)

    d = np.minimum(
        np.minimum(seg(tri[:, 0], tri[:, 1]), seg(tri[:, 1], tri[:, 2])), seg(tri[:, 2], tri[:, 0])
    )
    return np.where(inside_mask(tri, p), 0.0, d)


def longest_edge(tri: np.ndarray) -> np.ndarray:
    e = [np.linalg.norm(tri[:, i] - tri[:, (i + 1) % 3], axis=1) for i in range(3)]
    return np.maximum(np.maximum(e[0], e[1]), e[2])


def targets_in(tri: np.ndarray, targets: np.ndarray, edge: float) -> np.ndarray:
    """(M,) bool: does any triangle of tri contain target m (bounding prefilter, then barycentric)."""
    out = np.zeros(len(targets), dtype=bool)
    if len(tri) == 0 or len(targets) == 0:
        return out
    means = tri.mean(axis=1)
    for m, t in enumerate(targets):
        near = np.nonzero(np.abs(means - t).max(axis=1) <= edge)[0]
        if near.size:
            out[m] = bool(inside_mask(tri[near], t).any())
    return out


# ----------------------------------------------------------------------------- keep rules
@dataclass
class KeepContext:
    """What a keep rule may look at. ``cache`` persists across the steps of one solve."""

    lensmap: object
    triangles: CoordinateArrayTrianglesNp  # the step's search set (image plane)
    plane_triangles: object  # the same triangles traced (ArrayTrianglesNp)
    edge: float  # image-plane edge length at this step
    step: int
    n_steps: int
    config: "SolverConfig"
    cache: dict


def keep_strict(traced, image, beta_s, step, ctx):
    """A0: the library rule (source inside the straight-edged traced triangle)."""
    return np.asarray(Point(float(beta_s[0]), float(beta_s[1])).mask(traced), dtype=bool)


def make_fraction(config):
    """A1: keep when the source is within f x longest traced edge of the traced triangle."""
    f = float(config.f)

    def keep_fraction(traced, image, beta_s, step, ctx):
        strict = keep_strict(traced, image, beta_s, step, ctx)
        return strict | (tri_distance(traced, beta_s) <= f * longest_edge(traced))

    return keep_fraction


KEEP_RULES: dict[str, Callable] = {"strict": lambda config: keep_strict, "fraction": make_fraction}


def register_keep(name: str, factory: Callable):
    """factory(config) -> keep(traced, image, beta_s, step, ctx) -> bool mask."""
    KEEP_RULES[name] = factory


# ----------------------------------------------------------------------------- config
@dataclass
class SolverConfig:
    name: str = "A0_s1.0_D0"
    keep: object = "strict"  # rule name in KEEP_RULES, or a callable keep(...)
    f: float = 0.1  # fraction rule parameter
    n_tol_steps: int | None = (
        None  # tolerant rule for steps < n_tol_steps, then strict; None = always
    )
    neighbor_degree: int = 1
    retain: int = 0
    finishing: str = "D0"
    scale: float = 1.0
    precision: float = 0.001
    magnification_threshold: float = 0.1
    residual_threshold: float | None = 10.0
    params: dict = field(default_factory=dict)  # free parameters for custom rules

    def to_dict(self):
        d = asdict(self)
        d["keep"] = (
            self.keep if isinstance(self.keep, str) else getattr(self.keep, "__name__", "callable")
        )
        return d

    def keep_callable(self):
        if callable(self.keep):
            return self.keep
        return KEEP_RULES[self.keep](self)


@functools.lru_cache(maxsize=64)
def _limits(origin, size, scale):
    n = int(round(size / scale))
    grid = al.Grid2D.uniform(shape_native=(n, n), pixel_scales=scale, origin=origin)
    return grid


_INITIAL: dict = {}


def initial_triangles(lib, field_: dict, cfg: SolverConfig):
    """The library's step-0 container, memoised per (field, scale) so its vertices are built once
    (identical object, identical numbers; wall time only)."""
    key = (tuple(float(v) for v in field_["origin"]), float(field_["size"]), float(cfg.scale))
    if key not in _INITIAL:
        if len(_INITIAL) >= 6:
            _INITIAL.pop(next(iter(_INITIAL)))
        _INITIAL[key] = lib._initial_triangles(np)
    return _INITIAL[key]


def library_solver(field_: dict, cfg: SolverConfig):
    """The library PointSolver for a problem field {"origin": (y, x), "size": arcsec} at cfg's scale."""
    grid = _limits(
        tuple(float(v) for v in field_["origin"]), float(field_["size"]), float(cfg.scale)
    )
    return al.PointSolver.for_grid(
        grid=grid,
        pixel_scale_precision=cfg.precision,
        magnification_threshold=cfg.magnification_threshold,
        neighbor_degree=cfg.neighbor_degree,
        residual_threshold=cfg.residual_threshold,
    )


# ----------------------------------------------------------------------------- solver
def _union(base: CoordinateArrayTrianglesNp, others) -> CoordinateArrayTrianglesNp:
    parts = [base.coordinates]
    for o in others:
        assert (
            o.side_length == base.side_length
            and o.x_offset == base.x_offset
            and o.y_offset == base.y_offset
            and o.flipped == base.flipped
        ), "lattice frames differ"
        parts.append(o.coordinates)
    coords = np.unique(np.concatenate(parts).reshape(-1, 2), axis=0).astype(np.int32)
    return CoordinateArrayTrianglesNp(
        coordinates=coords,
        side_length=base.side_length,
        x_offset=base.x_offset,
        y_offset=base.y_offset,
        flipped=base.flipped,
    )


def solve(lensmap, beta_s, field_: dict, cfg: SolverConfig, targets=None) -> dict:
    """Solve one problem. ``targets`` (M,2): oracle roots tracked step by step for loss attribution.

    Returns images (K,2), per-step records, evaluation counts {step0, later, finish}, wall_s.
    """
    t0 = time.perf_counter()
    beta_s = np.asarray(beta_s, dtype=float)
    lib = library_solver(field_, cfg)
    keep = cfg.keep_callable()
    z = lensmap.source_redshift
    lensmap.reset_counters()
    targets = None if targets is None else np.asarray(targets, dtype=float).reshape(-1, 2)
    tris = initial_triangles(lib, field_, cfg)
    n_steps = lib.n_steps
    cache: dict = {}
    footprints: list = []
    records = []
    kept = tris.for_indexes(indexes=np.zeros(0, dtype=int))
    for step in range(n_steps):
        bucket = "step0" if step == 0 else "later"
        before = lensmap.counts[bucket]
        edge = float(tris.side_length)
        if len(tris) == 0:
            records.append(dict(step=step, edge=edge, searched=0, kept=0, kept_strict=0, evals=0))
            kept = tris
            break
        with lensmap.phase(bucket):
            plane = lib._plane_triangles(
                tracer=lensmap.tracer, triangles=tris, xp=np, plane_redshift=z
            )
        traced = np.asarray(plane.triangles)
        image = np.asarray(tris.triangles)
        strict = keep_strict(traced, image, beta_s, step, None)
        tolerant = cfg.n_tol_steps is None or step < cfg.n_tol_steps
        if tolerant and keep is not keep_strict:
            ctx = KeepContext(
                lensmap=lensmap,
                triangles=tris,
                plane_triangles=plane,
                edge=edge,
                step=step,
                n_steps=n_steps,
                config=cfg,
                cache=cache,
            )
            with lensmap.phase(bucket):  # any extra evaluations a rule makes belong to this step
                mask = np.asarray(keep(traced, image, beta_s, step, ctx), dtype=bool)
        else:
            mask = strict
        idx = np.nonzero(mask)[0]
        kept = tris.for_indexes(indexes=idx)
        nb = kept
        for _ in range(cfg.neighbor_degree):
            nb = nb.neighborhood()
        nxt = nb.up_sample()
        if cfg.retain > 0:
            footprints.append([kept, cfg.retain + 1])
            moved, alive = [], []
            for c, left in footprints:
                c = c.up_sample()
                moved.append(c)
                if left - 1 > 0:
                    alive.append([c, left - 1])
            footprints = alive
            nxt = _union(nxt, moved)
        rec = dict(
            step=step,
            edge=edge,
            searched=int(len(tris)),
            kept=int(idx.size),
            kept_strict=int(strict.sum()),
            evals=int(lensmap.counts[bucket] - before),
        )
        if targets is not None:
            rec["target_in_search"] = targets_in(image, targets, edge).tolist()
            rec["target_in_kept"] = targets_in(image[idx], targets, edge).tolist()
        records.append(rec)
        tris = nxt

    with lensmap.phase("finish"):
        if cfg.finishing == "D0":
            images, finish = _finish_d0(lib, lensmap, kept, beta_s, z)
        elif cfg.finishing == "D1":
            images, finish = _finish_d1(lib, lensmap, kept, beta_s, cfg)
        else:
            raise ValueError(cfg.finishing)
    return dict(
        images=images,
        records=records,
        counts=dict(lensmap.counts),
        n_steps=n_steps,
        n_final_kept=int(len(kept)),
        finish=finish,
        wall_s=time.perf_counter() - t0,
        max_kept=max((r["kept"] for r in records), default=0),
    )


def _finish_d0(lib, lensmap, kept, beta_s, z):
    """The library's _solve_array finishing (centroids, |mu| filter, residual filter, NaN removal)."""
    means = np.asarray(kept.means).reshape(-1, 2)
    if len(means) == 0:
        return np.zeros((0, 2)), dict(n_candidates=0)
    pts = lib._filter_low_magnification(
        tracer=lensmap.tracer, points=means, xp=np, plane_redshift=z
    )
    if lib.residual_threshold is not None and len(pts) > 0:
        pts = lib._filter_large_residual(
            tracer=lensmap.tracer,
            points=pts,
            source_plane_coordinate=(beta_s[0], beta_s[1]),
            xp=np,
            plane_redshift=z,
        )
    pts = np.asarray(pts, dtype=float).reshape(-1, 2)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    return pts, dict(n_candidates=int(len(means)))


def newton_polish(
    lensmap, x0, beta_s, tol=NEWTON_TOL, max_iter=NEWTON_MAX_ITER, max_step=NEWTON_MAX_STEP
):
    """Damped Newton on beta(theta) - beta_s with the FD Jacobian. Returns x, |r|, converged."""
    x = np.asarray(x0, dtype=float).reshape(-1, 2).copy()
    if not len(x):
        return x, np.zeros(0), np.zeros(0, dtype=bool)
    r = lensmap.beta(x) - beta_s
    n = np.hypot(r[:, 0], r[:, 1])
    active = np.isfinite(n) & (n >= tol)
    lams = 2.0 ** -np.arange(12)
    for _ in range(max_iter):
        idx = np.nonzero(active)[0]
        if not idx.size:
            break
        J = lensmap.jacobian(x[idx])
        det = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
        ok = np.isfinite(det) & (np.abs(det) > 1e-300)
        active[idx[~ok]] = False
        idx, J, det = idx[ok], J[ok], det[ok]
        if not idx.size:
            break
        ri = r[idx]
        dx = -np.stack(
            [
                (J[:, 1, 1] * ri[:, 0] - J[:, 0, 1] * ri[:, 1]) / det,
                (-J[:, 1, 0] * ri[:, 0] + J[:, 0, 0] * ri[:, 1]) / det,
            ],
            axis=1,
        )
        length = np.hypot(dx[:, 0], dx[:, 1])
        dx *= np.minimum(1.0, max_step / np.maximum(length, 1e-300))[:, None]
        trial = x[idx, None, :] + lams[None, :, None] * dx[:, None, :]
        tr = lensmap.beta(trial.reshape(-1, 2)).reshape(len(idx), len(lams), 2) - beta_s
        tn = np.hypot(tr[..., 0], tr[..., 1])
        better = np.isfinite(tn) & (tn < n[idx, None])
        has = better.any(axis=1)
        j = np.argmax(better, axis=1)
        acc = idx[has]
        x[acc] = trial[has, j[has]]
        r[acc] = tr[has, j[has]]
        n[acc] = tn[has, j[has]]
        active[idx[~has]] = False
        active &= n >= tol
    return x, n, n < tol


def _finish_d1(lib, lensmap, kept, beta_s, cfg):
    """Newton polish each final centroid; de-duplicate at 1e-4"; keep |mu| > threshold.

    A centroid whose Newton does not reach 1e-10" is dropped (counted in n_dropped_unconverged,
    with the smallest such residual in min_unconverged_residual).
    """
    means = np.asarray(kept.means).reshape(-1, 2)
    if len(means) == 0:
        return np.zeros((0, 2)), dict(n_candidates=0, n_converged=0)
    x, n, conv = newton_polish(lensmap, means, beta_s)
    ok = conv
    order = np.argsort(np.where(ok, n, np.inf))
    chosen = []
    for i in order:
        if not ok[i]:
            break
        if all(np.hypot(*(x[i] - x[j])) > D1_DEDUP for j in chosen):
            chosen.append(i)
    pts = x[chosen].reshape(-1, 2)
    if len(pts):
        J = lensmap.jacobian(pts)
        det = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
        with np.errstate(divide="ignore"):
            mu = 1.0 / det
        pts = pts[np.abs(mu) > cfg.magnification_threshold]
    unc = n[~conv]
    return pts, dict(
        n_candidates=int(len(means)),
        n_converged=int(conv.sum()),
        n_after_dedup=int(len(chosen)),
        n_dropped_unconverged=int((~conv).sum()),
        min_unconverged_residual=float(unc.min()) if unc.size else None,
    )


# ----------------------------------------------------------------------------- test
def _test():
    """keep=strict, nd=1, retain=0, D0 reproduces al.PointSolver exactly (simple truth + 3 galaxy problems)."""
    import cases as cs

    probs = (
        cs.get_problems("simple", n=0)
        + cs.get_problems("viz_cluster", n=0)[:1]
        + cs.get_problems("galaxy", n=3)
    )
    ok_all = True
    for p in probs:
        scales = (1.0,) if p.case in ("simple", "viz_cluster") else (0.2, 0.1)
        for s in scales:
            cfg = SolverConfig(name=f"A0_s{s}_D0", scale=s)
            ours = solve(p.lensmap, p.beta, p.field, cfg)["images"]
            lib = library_solver(p.field, cfg)
            ref = lib.solve(
                tracer=p.lensmap.raw_tracer,
                source_plane_coordinate=tuple(p.beta),
                plane_redshift=p.lensmap.source_redshift,
            )
            ref = np.asarray(ref.array if hasattr(ref, "array") else ref, dtype=float).reshape(
                -1, 2
            )
            same = ours.shape == ref.shape and np.array_equal(ours, ref)
            ok_all &= bool(same)
            print(
                f"  {p.label:<28} scale {s:<4} library {len(ref)} images, proto {len(ours)}: identical={same}"
            )
    print("EXACT-REPRODUCTION TEST:", "PASS" if ok_all else "FAIL")
    return ok_all


if __name__ == "__main__":
    import sys

    if "--test" in sys.argv:
        sys.exit(0 if _test() else 1)
