"""Review probe 2: coarse lattice seeds + model-informed ring seeds around every mass-profile centre
(radii 0.1-1.5", 12 angles), fixed-iteration Newton. Simple cluster, family point_0 (z=1).
Also repeats on 20 random sources drawn by image-plane sampling (beta = traced(theta), theta uniform
in +-20"), judged against the oracle. Diagnostic only."""
import sys, json, time
import numpy as np
import autolens as al
sys.path.insert(0, "/home/jammy/Code/PyAutoLabs/lens/autolens_profiling/scripts/cluster/image_plane")
import _oracle as orc
import seed_newton_probe as snp  # reuses tracer, traced()
tracer, traced = snp.tracer, snp.traced

centres = []
for g in tracer.galaxies:
    for mp in g.cls_list_from(cls=al.mp.MassProfile) if hasattr(g, "cls_list_from") else []:
        if hasattr(mp, "centre"):
            centres.append(tuple(mp.centre))
centres = np.unique(np.round(np.array(centres), 6), axis=0)
print("profile centres", len(centres), flush=True)
radii = np.array([0.1, 0.2, 0.35, 0.6, 1.0, 1.5]); ang = np.linspace(0, 2 * np.pi, 12, endpoint=False)
ring = (radii[:, None, None] * np.stack([np.sin(ang), np.cos(ang)], -1)[None]).reshape(-1, 2)
ring_seeds = (centres[:, None, :] + ring[None]).reshape(-1, 2)

def newton(x, beta, j, cap, n_iter=40):
    e = 1e-6
    for _ in range(n_iter):
        f = traced(x, j) - beta
        J = np.empty((len(x), 2, 2))
        for k in range(2):
            d = np.zeros(2); d[k] = e
            J[:, :, k] = (traced(x + d, j) - traced(x - d, j)) / (2 * e)
        with np.errstate(all="ignore"):
            dx = np.nan_to_num(np.linalg.solve(J, -f[..., None])[..., 0])
        L = np.hypot(dx[:, 0], dx[:, 1]); s = np.minimum(1, cap / np.maximum(L, 1e-300))
        x = x + s[:, None] * dx
    res = np.hypot(*(traced(x, j) - beta).T)
    x = x[res < 1e-8]
    out = []
    for p in x:
        if not any(np.hypot(*(p - q)) < 1e-5 for q in out):
            out.append(p)
    return np.array(out).reshape(-1, 2)

def lattice_seeds(beta, j, h, half=50.0):
    ys = np.arange(-half, half + 0.5 * h, h); xs = ys.copy()
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    r = (traced(np.stack([yy.ravel(), xx.ravel()], 1), j) - beta).reshape(len(ys), len(xs), 2)
    m = np.hypot(r[..., 0], r[..., 1]); c = m[1:-1, 1:-1]; ismin = np.ones_like(c, bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                ismin &= c <= m[1 + dy:len(ys) - 1 + dy, 1 + dx:len(xs) - 1 + dx]
    iy, ix = np.nonzero(ismin)
    cor = np.stack([r[:-1, :-1], r[1:, :-1], r[:-1, 1:], r[1:, 1:]])
    cell = np.all((cor.min(0) <= 0) & (cor.max(0) >= 0), -1); cy, cx = np.nonzero(cell)
    return np.concatenate([np.stack([ys[iy + 1], xs[ix + 1]], 1), np.stack([ys[cy] + h / 2, xs[cx] + h / 2], 1)])

rng = np.random.default_rng(7)
z = 1.0; j = tracer.plane_index_via_redshift_from(redshift=z)
thetas = rng.uniform(-20, 20, size=(20, 2))
betas = [np.array([0.3, 0.5])] + list(traced(thetas, j))
eq = orc.LensEquation(tracer)
tot = {}
records = []
t0 = time.time()
for b in betas:
    o = orc.solve(eq, j, b, box=(-60, 60, -60, 60), h=0.1, stability=False)
    T = np.array([d["position"] for d in o["roots"] if d["accepted"] and abs(d["magnification"]) > 0.1]).reshape(-1, 2)
    rec = {"beta": b.tolist(), "n_truth": len(T)}
    for name, fn in {
        "lattice2.0": lambda: newton(lattice_seeds(b, j, 2.0), b, j, 4.0),
        "lattice2.0+rings": lambda: newton(np.concatenate([lattice_seeds(b, j, 2.0), ring_seeds]), b, j, 4.0),
        "lattice1.0": lambda: newton(lattice_seeds(b, j, 1.0), b, j, 2.0),
        "triangle1.0": lambda: np.asarray(al.PointSolver.for_grid(grid=al.Grid2D.uniform(shape_native=(100, 100), pixel_scales=1.0), pixel_scale_precision=0.001, magnification_threshold=0.1).solve(tracer=tracer, source_plane_coordinate=tuple(b), plane_redshift=z)).reshape(-1, 2),
    }.items():
        F = fn()
        miss = [t.tolist() for t in T if not len(F) or np.min(np.hypot(*(F - t).T)) >= 0.01]
        rec[name] = len(miss)
        tot[name] = tot.get(name, 0) + len(miss)
    records.append(rec)
    if time.time() - t0 > 230:
        print("time cap", flush=True); break
print("ring seeds", len(ring_seeds), "sources", len(records), "truth roots", sum(r["n_truth"] for r in records))
print("misses:", tot)
json.dump(dict(totals=tot, records=records, n_ring_seeds=len(ring_seeds)), open(sys.argv[1], "w"), indent=1)
