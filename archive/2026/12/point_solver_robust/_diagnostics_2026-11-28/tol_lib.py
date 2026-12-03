"""Prototype: the PointSolver loop with a tolerant containment test (diagnostic only, no library edit).

A triangle is kept when the source lies inside its traced image (the library rule) OR within
f x (longest traced edge) of it. f = 0 reproduces the library.
"""
import numpy as np

import autolens as al
from autoarray.structures.triangles.shape import Point


def tri_dist_vec(tri, p):
    """Distance from p to each triangle in tri (N,3,2); 0 inside."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]

    def seg(a, b):
        ab = b - a
        t = np.clip(((p[None] - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-300), 0, 1)
        return np.linalg.norm(p[None] - (a + t[:, None] * ab), axis=1)

    d = np.minimum(np.minimum(seg(a, b), seg(b, c)), seg(c, a))
    v0, v1, v2 = c - a, b - a, p[None] - a
    d00 = (v0 * v0).sum(1); d01 = (v0 * v1).sum(1); d02 = (v0 * v2).sum(1)
    d11 = (v1 * v1).sum(1); d12 = (v1 * v2).sum(1)
    den = d00 * d11 - d01 * d01
    den = np.where(den == 0, 1e-300, den)
    u = (d11 * d02 - d01 * d12) / den
    v = (d00 * d12 - d01 * d02) / den
    ins = (u >= 0) & (v >= 0) & (u + v <= 1)
    return np.where(ins, 0.0, d)


def size_vec(tri):
    e = [np.linalg.norm(tri[:, i] - tri[:, (i + 1) % 3], axis=1) for i in range(3)]
    return np.maximum(np.maximum(e[0], e[1]), e[2])


def solve_tolerant(tracer, centre, z, scale, field, f, origin=(0.0, 0.0), precision=0.001, mag=0.1,
                   f_steps=None):
    """f_steps: apply the tolerance only for the first f_steps steps (None = every step)."""
    n = int(round(field / scale))
    grid = al.Grid2D.uniform(shape_native=(n, n), pixel_scales=scale, origin=origin)
    solver = al.PointSolver.for_grid(grid=grid, pixel_scale_precision=precision, magnification_threshold=mag)
    beta = np.asarray(centre, float)
    shape = Point(*centre)
    tris = solver._initial_triangles(np)
    kept_counts, searched = [], []
    for number in range(solver.n_steps):
        plane = solver._plane_triangles(tracer=tracer, triangles=tris, xp=np, plane_redshift=float(z))
        idx = np.asarray(plane.containing_indices(shape=shape))
        if f > 0 and (f_steps is None or number < f_steps):
            pt = np.asarray(plane.triangles)
            near = np.where(tri_dist_vec(pt, beta) <= f * size_vec(pt))[0]
            idx = np.union1d(idx, near)
        kept = tris.for_indexes(indexes=idx)
        searched.append(len(tris))
        kept_counts.append(len(idx))
        tris = kept.neighborhood().up_sample()
    means = np.asarray(kept.means).reshape(-1, 2)
    if len(means):
        pts = solver._filter_low_magnification(tracer=tracer, points=means, xp=np, plane_redshift=float(z))
        pts = solver._filter_large_residual(tracer=tracer, points=pts, source_plane_coordinate=tuple(centre),
                                            xp=np, plane_redshift=float(z))
        pts = np.asarray(pts)
        pts = pts[np.all(np.isfinite(pts), axis=1)]
    else:
        pts = np.zeros((0, 2))
    out = []
    for p in pts:  # dedup at 0.01"
        if not any(np.linalg.norm(p - q) < 0.01 for q in out):
            out.append(p)
    return np.array(out).reshape(-1, 2), kept_counts, searched
