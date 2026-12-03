"""Does the LIBRARY triangle PointSolver search the whole extent it is given? Library code only."""
import numpy as np
import autolens as al

def in_any(V, P):
    a, b, c = V[:, 0], V[:, 1], V[:, 2]
    def cr(u, v, p):
        return (v[None, :, 0]-u[None, :, 0])*(p[:, None, 1]-u[None, :, 1]) - (v[None, :, 1]-u[None, :, 1])*(p[:, None, 0]-u[None, :, 0])
    out = np.zeros(len(P), bool)
    for i in range(0, len(P), 2000):
        p = P[i:i+2000]
        s1, s2, s3 = cr(a, b, p), cr(b, c, p), cr(c, a, p)
        out[i:i+2000] = (((s1 >= 0) & (s2 >= 0) & (s3 >= 0)) | ((s1 <= 0) & (s2 <= 0) & (s3 <= 0))).any(1)
    return out

lens = al.Galaxy(redshift=0.5, mass=al.mp.Isothermal(centre=(0.0, 0.0), ell_comps=(0.05, 0.1), einstein_radius=1.2),
                 shear=al.mp.ExternalShear(gamma_1=0.03, gamma_2=-0.02))
src = al.Galaxy(redshift=1.0)
tracer = al.Tracer(galaxies=[lens, src])

for shape, ps, label in [((35, 35), 0.2, "galaxy, workspace-style 0.2\" grid"), ((100, 100), 1.0, "cluster, workspace-style 1.0\" grid")]:
    grid = al.Grid2D.uniform(shape_native=shape, pixel_scales=ps)
    solver = al.PointSolver.for_grid(grid=grid, pixel_scale_precision=0.001, magnification_threshold=0.1)
    tris = solver._initial_triangles(np)
    V = np.asarray(tris.triangles, float)            # (N, 3, 2) in (y, x)
    ly0, ly1, lx0, lx1 = solver.y_min, solver.y_max, solver.x_min, solver.x_max
    h = 0.5 * shape[0] * ps                      # the FULL extent of the grid passed in (pixel outer edges)
    y0, y1, x0, x1 = -h, h, -h, h
    print(f"\n  solver stored limits (pixel centres) y [{ly0:.2f},{ly1:.2f}] x [{lx0:.2f},{lx1:.2f}]; grid full extent +-{h}")
    rng = np.random.default_rng(0)
    P = np.stack([rng.uniform(y0, y1, 40000), rng.uniform(x0, x1, 40000)], 1)
    cov = in_any(V, P)
    unc = P[~cov]
    print(f"{label}: tested box y [{y0:.2f},{y1:.2f}] x [{x0:.2f},{x1:.2f}] scale {solver.scale}; {len(V)} triangles, "
          f"lattice extent y [{V[...,0].min():.3f},{V[...,0].max():.3f}] x [{V[...,1].min():.3f},{V[...,1].max():.3f}]")
    print(f"  uniform points in the full grid extent not in any step-0 triangle: {len(unc)} of {len(P)} ({100*len(unc)/len(P):.2f} %)")
    if len(unc):
        d = np.minimum.reduce([unc[:, 0]-y0, y1-unc[:, 0], unc[:, 1]-x0, x1-unc[:, 1]])
        near_y = np.minimum(unc[:, 0]-y0, y1-unc[:, 0]) < np.minimum(unc[:, 1]-x0, x1-unc[:, 1])
        print(f"  uncovered points: max depth from the box edge {d.max():.3f}\"; nearest edge is a y edge for {near_y.sum()}, an x edge for {(~near_y).sum()}")
    if "galaxy" not in label:
        continue
    # Plant images: theta in the uncovered band (and a control just inside the lattice), beta = theta - alpha(theta)
    def test(thetas, tag):
        lost = 0
        for th in thetas:
            g = al.Grid2DIrregular([tuple(th)])
            alpha = np.asarray(tracer.deflections_yx_2d_from(grid=g))[0]
            beta = th - alpha
            mag = float('nan')
            out = np.asarray(solver.solve(tracer=tracer, source_plane_coordinate=tuple(beta)))
            dmin = np.min(np.hypot(*(out - th).T)) if len(out) else np.inf
            found = dmin < 0.01
            lost += (not found)
            print(f"    {tag} theta ({th[0]:+.3f},{th[1]:+.3f}) mu {mag:+.2f} -> solver returned {len(out)} images, nearest {dmin:.4f}\" : {'FOUND' if found else 'LOST'}")
        return lost
    pick = unc[np.argsort(-np.minimum.reduce([unc[:, 0]-y0, y1-unc[:, 0]]))][:8]     # deepest uncovered points
    n_lost = test(pick, "uncovered")
    ctrl = pick.copy(); ctrl[:, 0] = np.sign(ctrl[:, 0]) * (np.abs(ctrl[:, 0]) - 0.3)  # same x, 0.3" further in
    assert in_any(V, ctrl).all()
    n_ctrl = test(ctrl, "control  ")
    print(f"  planted in the uncovered band: {n_lost} of {len(pick)} lost; controls 0.3\" further in: {n_ctrl} of {len(ctrl)} lost")
