"""Review probe: lattice seeds (local minima of |r| + sign-change cells) + fixed-iteration Newton,
vs the library triangle PointSolver, on the Simple cluster truth (both families). Oracle is the
reference (autolens_profiling _oracle.solve). NumPy, diagnostic only."""
import sys, time, json
import numpy as np
import autolens as al
sys.path.insert(0, "/home/jammy/Code/PyAutoLabs/lens/autolens_profiling/scripts/cluster/image_plane")
import _oracle as orc

D = "/home/jammy/Code/PyAutoLabs/lens/autolens_visualization/dataset/cluster/simple/"
tracer = al.from_json(D + "tracer.json")
fams = [((0.3, 0.5), 1.0), ((-0.8, 1.2), 2.0)]
HALF = 50.0

def traced(points, j):
    return np.asarray(tracer.traced_grid_2d_list_from(grid=al.Grid2DIrregular(points))[j])

def seed_newton(beta, j, h, n_iter=40):
    ys = np.arange(-HALF, HALF + 0.5 * h, h); xs = ys.copy()
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    pts = np.stack([yy.ravel(), xx.ravel()], 1)
    r = (traced(pts, j) - beta).reshape(len(ys), len(xs), 2)
    m = np.hypot(r[..., 0], r[..., 1])
    c = m[1:-1, 1:-1]; ismin = np.ones_like(c, bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                ismin &= c <= m[1 + dy:len(ys) - 1 + dy, 1 + dx:len(xs) - 1 + dx]
    iy, ix = np.nonzero(ismin)
    seeds = [np.stack([ys[iy + 1], xs[ix + 1]], 1)]
    cor = np.stack([r[:-1, :-1], r[1:, :-1], r[:-1, 1:], r[1:, 1:]])
    cell = np.all((cor.min(0) <= 0) & (cor.max(0) >= 0), -1)
    iy, ix = np.nonzero(cell)
    seeds.append(np.stack([ys[iy] + h / 2, xs[ix] + h / 2], 1))
    x = np.concatenate(seeds)
    n_seeds = len(x)
    e = 1e-6
    for _ in range(n_iter):  # fixed iterations, damped, step cap 2h (static-shape friendly)
        f = traced(x, j) - beta
        J = np.empty((len(x), 2, 2))
        for k in range(2):
            d = np.zeros(2); d[k] = e
            J[:, :, k] = (traced(x + d, j) - traced(x - d, j)) / (2 * e)
        with np.errstate(all="ignore"):
            dx = np.linalg.solve(J, -f[..., None])[..., 0]
        dx = np.nan_to_num(dx)
        L = np.hypot(dx[:, 0], dx[:, 1]); s = np.minimum(1, 2 * h / np.maximum(L, 1e-300))
        x = x + s[:, None] * dx
    res = np.hypot(*(traced(x, j) - beta).T)
    x = x[res < 1e-8]
    out = []
    for p in x:
        if not any(np.hypot(*(p - q)) < 1e-5 for q in out):
            out.append(p)
    return np.array(out).reshape(-1, 2), n_seeds, len(ys) * len(xs)

def mag(points, z):
    if len(points) == 0:
        return np.zeros(0)
    return np.asarray(al.LensCalc.from_tracer(tracer=tracer, use_multi_plane=True, plane_j=tracer.plane_index_via_redshift_from(redshift=z)).magnification_2d_via_hessian_from(grid=al.Grid2DIrregular(points))) if False else None

report = {}
for beta, z in fams:
    j = tracer.plane_index_via_redshift_from(redshift=z)
    beta = np.asarray(beta)
    eq = orc.LensEquation(tracer)
    t = time.time()
    o = orc.solve(eq, j, beta, box=(-60, 60, -60, 60), h=0.1, stability=False)
    truth = [(d["position"], d["magnification"]) for d in o["roots"] if d["accepted"] and abs(d["magnification"]) > 0.1]
    print(f"z={z} oracle {len(truth)} roots |mu|>0.1, {time.time()-t:.1f}s", [(np.round(p,3).tolist(), round(m,2)) for p,m in truth], flush=True)
    T = np.array([p for p, _ in truth])
    rows = {}
    def judge(found):
        found = np.asarray(found).reshape(-1, 2)
        hit = [bool(len(found)) and np.min(np.hypot(*(found - t).T)) < 0.01 for t in T]
        return hit
    for h in (2.0, 1.0, 0.5):
        t = time.time()
        sn, ns, nl = seed_newton(beta, j, h)
        hit = judge(sn)
        rows[f"seed_newton_h{h}"] = dict(found_n=len(sn), hits=sum(hit), missed=[T[k].tolist() for k in range(len(T)) if not hit[k]], n_seeds=int(ns), n_lattice=int(nl), seconds=round(time.time() - t, 2))
    for scale in (2.0, 1.0, 0.5):
        n = int(round(2 * HALF / scale))
        grid = al.Grid2D.uniform(shape_native=(n, n), pixel_scales=scale)
        solver = al.PointSolver.for_grid(grid=grid, pixel_scale_precision=0.001, magnification_threshold=0.1)
        tri = np.asarray(solver.solve(tracer=tracer, source_plane_coordinate=tuple(beta), plane_redshift=z))
        hit = judge(tri)
        rows[f"triangle_s{scale}"] = dict(found_n=len(tri), hits=sum(hit), missed=[T[k].tolist() for k in range(len(T)) if not hit[k]])
    report[str(z)] = dict(n_truth=len(T), truth=[(p, m) for p, m in truth], rows=rows)
    for k, v in rows.items():
        print(" ", k, v, flush=True)
json.dump(report, open(sys.argv[1], "w"), indent=1, default=str)
