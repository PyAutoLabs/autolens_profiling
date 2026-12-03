"""Step-by-step trace of the triangle PointSolver around a known missed image (diagnostic only)."""
import sys

import numpy as np

sys.path.insert(0, "/mnt/c/Users/Jammy/Workspace/Science/scratch/cluster_solver_grid_2026-11-28")
sys.path.insert(0, "/home/jammy/Code/PyAutoLabs/lens/autolens_profiling/scripts/cluster/image_plane")

import autolens as al
from autoarray.structures.triangles.shape import Point

import grid_lib as gl
import _oracle


def inside(tri, p):
    """tri (N,3,2), p (2,) -> bool (N,), barycentric point-in-triangle."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    v0, v1, v2 = c - a, b - a, p[None] - a
    d00 = (v0 * v0).sum(1); d01 = (v0 * v1).sum(1); d02 = (v0 * v2).sum(1)
    d11 = (v1 * v1).sum(1); d12 = (v1 * v2).sum(1)
    den = d00 * d11 - d01 * d01
    den = np.where(den == 0, 1e-300, den)
    u = (d11 * d02 - d01 * d12) / den
    v = (d00 * d12 - d01 * d02) / den
    return (u >= 0) & (v >= 0) & (u + v <= 1)


def seg_dist(p, a, b):
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-300), 0, 1)
    return float(np.linalg.norm(p - (a + t * ab)))


def tri_dist(tri, p):
    if inside(tri[None], p)[0]:
        return 0.0
    return min(seg_dist(p, tri[i], tri[(i + 1) % 3]) for i in range(3))


def signed_area(tri):
    a, b, c = tri
    return 0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def trace(tracer, centre, z, target, scale, field, origin=(0.0, 0.0), precision=0.001, neighbor_degree=1):
    target = np.asarray(target, float)
    beta = np.asarray(centre, float)
    n = int(round(field / scale))
    grid = al.Grid2D.uniform(shape_native=(n, n), pixel_scales=scale, origin=origin)
    solver = al.PointSolver.for_grid(grid=grid, pixel_scale_precision=precision, magnification_threshold=0.1,
                                     neighbor_degree=neighbor_degree)
    rows = []
    first_lost = None
    for step in solver.steps(tracer=tracer, shape=Point(*centre), xp=np, plane_redshift=float(z)):
        init = np.asarray(step.initial_triangles.triangles)
        kept = np.asarray(step.filtered_triangles.triangles).reshape(-1, 3, 2)
        ups = np.asarray(step.up_sampled.triangles).reshape(-1, 3, 2)
        in_init = inside(init, target)
        in_kept = inside(kept, target).any() if len(kept) else False
        in_ups = inside(ups, target).any() if len(ups) else False
        dk = float(np.linalg.norm(kept.mean(1) - target, axis=1).min()) if len(kept) else np.inf
        edge = scale / 2 ** step.number
        row = dict(step=step.number, edge=edge, n_init=len(init), n_kept=len(kept),
                   target_in_search=bool(in_init.any()), target_in_kept=bool(in_kept),
                   target_in_next_search=bool(in_ups), nearest_kept=dk)
        if in_init.any():
            i = int(np.where(in_init)[0][0])
            ptri = np.asarray(step.plane_triangles.triangles)[i]
            row["beta_dist_to_traced_tri"] = tri_dist(ptri, beta)
            row["area_ratio"] = signed_area(ptri) / signed_area(init[i])
            row["traced_tri_size"] = float(max(np.linalg.norm(ptri[k] - ptri[(k + 1) % 3]) for k in range(3)))
        rows.append(row)
        if first_lost is None and not in_ups:
            first_lost = step.number
    out = gl.solve_np(solver, tracer, tuple(centre), z)
    found = bool(len(out) and np.linalg.norm(out - target, axis=1).min() < 0.01)
    return rows, first_lost, found


def show(rows, first_lost, found, label):
    print(f"\n-- {label}: final solve finds target = {found}; target first leaves the search at step {first_lost}")
    for r in rows:
        extra = ""
        if "beta_dist_to_traced_tri" in r:
            extra = (f" | triangle holding target: beta is {r['beta_dist_to_traced_tri']:.4f}\" from its traced image"
                     f" (traced size {r['traced_tri_size']:.3f}\", area ratio {r['area_ratio']:+.3f})")
        print(f"   step {r['step']:2d} edge {r['edge']:.4f}\" searched {r['n_init']:7d} kept {r['n_kept']:3d}"
              f" in_search={int(r['target_in_search'])} in_kept={int(r['target_in_kept'])}"
              f" in_next={int(r['target_in_next_search'])} nearest_kept={r['nearest_kept']:.3f}\"" + extra)
        if not r["target_in_search"]:
            break


def oracle_local(tracer, centre, z, target, half=3.0, h=0.02):
    eq = _oracle.LensEquation(tracer)
    idx = tracer.plane_index_via_redshift_from(redshift=float(z))
    box = (target[0] - half, target[0] + half, target[1] - half, target[1] + half)
    res = _oracle.solve(eq, idx, np.asarray(centre, float), box, h)
    return res


def show_oracle(res, target):
    print(f"   oracle local box: {res['n_accepted']} accepted roots, stable={res['stability']['stable']}")
    for d in res["roots"]:
        p = np.asarray(d["position"])
        print(f"     root ({p[0]:+.4f}, {p[1]:+.4f}) |r|={d['residual']:.1e} mu={d['magnification']:+.3f} parity={d['parity']:+d}"
              f" accepted={d['accepted']} dist_to_target={np.linalg.norm(p - np.asarray(target)):.4f}")
