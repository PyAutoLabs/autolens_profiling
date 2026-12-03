"""Targeted and fresh validation test sets (validation worker, 2026-11-28).

    get_targeted(case) -> list[cases.Problem]      (seeded, reproducible)

Every problem carries ``meta["scale"]`` in {"galaxy", "cluster"} (which solver settings apply) and
``oracle`` = {"box", "h"} plus optionally ``"local": [{"box", "h"}, ...]`` (extra fine oracle boxes
around small members; truth_targeted.py merges them with the full-box oracle).

Lenses (all profile families have a Certified bound unless stated)
------
cluster host   dPIEMassB0Sph(ra 4", rs 150", b0 20.3") + ExternalShear(0.06, 0.04), z 0.5 -> 1.0.
               theta_E ~ 15" (measured, stored in meta). Smooth, no members. Field 100" at (0, 0).
galaxy host    dPIEMassB0Sph(ra 0.15", rs 30", b0 1.8") + ExternalShear(0.05, -0.03), z 0.5 -> 1.0.
               theta_E ~ 1.6". Field 7" at (0, 0).
member         dPIEMassB0Sph(ra = 0 or 0.3 theta_m, rs = max(5", 10 theta_m), b0 = theta_m): b0 is the
               member's nominal Einstein radius (exact for a zero-core member with b0 << rs).

Cases
-----
open_fold_cluster / open_fold_galaxy
    Critical curves from det A = 0 on a fine grid (contourpy), vertices Newton-refined onto det A = 0,
    mapped to the source plane. Tangential vs radial by sign(tr A). Cusps: where the critical-curve
    tangent is parallel to the null eigenvector of A. Fold points: 2 per cusp-to-cusp arc (at 1/3 and
    2/3 of the arc) on the tangential caustic (8 for 4 cusps), 8 equally spaced on the radial caustic.
    At each fold point the inside direction is sign(w . n) n, n the caustic normal and w the second
    derivative of beta along the null eigenvector (images exist on that side). Sources at
    beta_c +- d n_in, d in D_FOLD. Cusps: beta_cusp +- d u, u the cusp axis (into the cusp),
    d in D_CUSP. Expected image count = 1 + 2 x (number of caustic polygons containing the source,
    even-odd rule); for d < D_REF the count at D_REF on the same side is used (the polygon is not
    accurate at 1e-4"), and a consistency flag records whether count(+D_REF) = count(-D_REF) + 2.
member_sweep
    Cluster host + one zero-core member, theta_m 0.2", swept over the 2" x 2" square
    [16, 18] x [0, 2] (y, x) in a 7 x 7 grid (the square spans one Adaptive h = 2" cell, with lattice
    nodes at its corners, and four 1" triangle-baseline cells). For each member position, 3 sources
    with an image placed at member + delta, |delta| = 0.15, 0.30, 0.45" (angles 30, 150, 270 deg):
    beta = beta(member + delta). Local oracle box +-2" round the member at h 0.01".
member_size
    Cluster host + one member at (16.3, 0.7), theta_m in {0.02, 0.05, 0.1, 0.2, 0.5, 1.0}", zero-core
    and cored (ra = 0.3 theta_m). 10 sources each: theta uniform in the disc of radius 3 theta_m round
    the member, beta = beta(theta). Local oracle box +-(3 theta_m + 1") at h = theta_m / 20.
field_edge
    Cluster host, field 100" with origin (0, 38) so its x = -12" edge cuts the Einstein ring.
    Image placed at x = -12 + delta, delta in {0.2, 1, 2, -0.3 (outside)}, y in 10 values in
    [-12, 12]; beta = beta(theta). Oracle box +-60" (covers both sides of the edge).
smooth_control
    Cluster host, 60 sources by image-plane sampling: 30 theta uniform over the field, 30 uniform in
    the disc r < 25" (where multiple images form).
two_plane
    Galaxy SIE (theta_E 1.6", ell (0.1, 0.05)) + shear at z 0.5; a perturbing IsothermalSph
    (theta_E 0.15") at z 0.8 (behind the lens) or z 0.3 (in front), 3 positions each; source z 2.0.
    5 sources per tracer: 3 theta in a 0.5" disc round the perturber's nominal centre, 2 in the
    annulus 1.0-2.2" (beta = beta(theta)). Oracle box +-4" at h 0.01. Certified refuses (two planes).
high_mag_viz / high_mag_pandora
    viz_cluster truth model / Pandora quick-fit model; theta uniform in the field, kept if
    |mu(theta)| > 20, beta = beta(theta); source plane alternates over the model's source redshifts.
galaxy_fresh, galaxy_subhalo_fresh, simple_fresh, viz_cluster_fresh
    cases.py builders with NEW seeds (FRESH_SEEDS); the truth draw (row 0) is excluded for clusters.
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import dataclasses
import math

import numpy as np

import cases as cs
from cases import Problem, LensMap, DeflectionCache

import autolens as al

Z_LENS, Z_SRC = 0.5, 1.0
CL_FIELD = {"origin": (0.0, 0.0), "size": 100.0}
GAL_FIELD = {"origin": (0.0, 0.0), "size": 7.0}
CL_ORACLE = {"box": (-60.0, 60.0, -60.0, 60.0), "h": 0.1}
GAL_ORACLE = {"box": (-4.0, 4.0, -4.0, 4.0), "h": 0.02}
D_FOLD = (1e-4, 1e-3, 1e-2, 3e-2, 0.1, 0.3)
D_CUSP = (1e-3, 1e-2, 0.1)
D_REF = {"cluster": 0.01, "galaxy": 0.002}
CRIT_GRID = {
    "cluster": (25.0, 0.02),
    "galaxy": (2.6, 0.002),
}  # half-width, spacing of the det A grid
MEMBER_SIZES = (0.02, 0.05, 0.1, 0.2, 0.5, 1.0)
FRESH_SEEDS = {
    "galaxy": 9101,
    "galaxy_subhalo": 9202,
    "simple_prior": 9303,
    "simple_stress": 9404,
    "viz": 9505,
}
# brief asked simple 40 + 40 and viz 20 draws, Pandora 12 high-mag sources; cut for the ~40 min oracle budget
# (cluster oracle ~10 s per problem): simple 10 + 10, viz 10, Pandora 8
FRESH_COUNTS = {
    "galaxy": 150,
    "galaxy_subhalo": 150,
    "simple_prior": 10,
    "simple_stress": 10,
    "viz": 10,
}
BRIEF_COUNTS = {"simple_prior": 40, "simple_stress": 40, "viz": 20, "high_mag_pandora": 12}


# ----------------------------------------------------------------------------- lenses
def cluster_host_profiles():
    return dict(
        host=al.mp.dPIEMassB0Sph(centre=(0.0, 0.0), ra=4.0, rs=150.0, b0=20.3),
        shear=al.mp.ExternalShear(gamma_1=0.06, gamma_2=0.04),
    )


def galaxy_host_profiles():
    return dict(
        host=al.mp.dPIEMassB0Sph(centre=(0.0, 0.0), ra=0.15, rs=30.0, b0=1.8),
        shear=al.mp.ExternalShear(gamma_1=0.05, gamma_2=-0.03),
    )


def member_profile(centre, theta_m, cored=False):
    return al.mp.dPIEMassB0Sph(
        centre=(float(centre[0]), float(centre[1])),
        ra=0.3 * theta_m if cored else 0.0,
        rs=max(5.0, 10.0 * theta_m),
        b0=float(theta_m),
    )


def make_tracer(host: dict, member=None, z_src=Z_SRC):
    gals = [al.Galaxy(redshift=Z_LENS, **host)]
    if member is not None:
        gals.append(al.Galaxy(redshift=Z_LENS, mass=member))
    return al.Tracer(galaxies=gals + [al.Galaxy(redshift=z_src)])


def einstein_radius_numeric(lm, rmax):
    """Radius of the tangential critical curve along +x and +y (mean): the effective theta_E."""
    from scipy.optimize import brentq

    out = []
    for u in (np.array([0.0, 1.0]), np.array([1.0, 0.0])):

        def f(r):
            J = lm.jacobian((r * u)[None])[0]
            # tangential eigenvalue 1 - kappa - gamma: the smaller eigenvalue
            return float(np.linalg.eigvalsh(0.5 * (J + J.T)).min())

        rs = np.linspace(0.05 * rmax, rmax, 200)
        v = [f(r) for r in rs]
        k = [i for i in range(len(v) - 1) if v[i] < 0 <= v[i + 1]]
        out.append(brentq(f, rs[k[-1]], rs[k[-1] + 1]) if k else float("nan"))
    return float(np.nanmean(out))


# ----------------------------------------------------------------------------- caustics
def _det(J):
    return J[..., 0, 0] * J[..., 1, 1] - J[..., 0, 1] * J[..., 1, 0]


def _refine_on_critical(lm, pts, n_iter=4, step=1e-4):
    """Newton along grad det A onto det A = 0 (vectorised)."""
    p = pts.copy()
    for _ in range(n_iter):
        n = len(p)
        dy, dx = np.array([step, 0.0]), np.array([0.0, step])
        J = lm.jacobian(np.concatenate([p, p + dy, p - dy, p + dx, p - dx]))
        d = _det(J)
        d0 = d[:n]
        g = np.stack(
            [
                (d[n : 2 * n] - d[2 * n : 3 * n]) / (2 * step),
                (d[3 * n : 4 * n] - d[4 * n :]) / (2 * step),
            ],
            1,
        )
        g2 = (g**2).sum(1)
        mv = (d0 / np.maximum(g2, 1e-300))[:, None] * g
        mv_n = np.hypot(*mv.T)
        cap = 5 * step
        mv *= np.minimum(1.0, cap / np.maximum(mv_n, 1e-300))[:, None]
        p = p - mv
    return p


def _even_odd(poly, pts):
    """Even-odd point-in-polygon, poly (M,2) closed implicitly, pts (N,2) -> bool (N,)."""
    y, x = poly[:, 0], poly[:, 1]
    y2, x2 = np.roll(y, -1), np.roll(x, -1)
    py, px = pts[:, 0][:, None], pts[:, 1][:, None]
    cond = (y[None] > py) != (y2[None] > py)
    with np.errstate(all="ignore"):
        xint = x[None] + (py - y[None]) * (x2 - x)[None] / (y2 - y)[None]
    return (np.sum(cond & (px < xint), axis=1) % 2).astype(bool)


def find_caustics(lm, scale):
    """Critical curves and caustics of a single-plane lens: list of dicts with theta, beta, kind, cusps."""
    import contourpy

    half, h = CRIT_GRID[scale]
    ax = np.arange(-half, half + 0.5 * h, h)
    yy, xx = np.meshgrid(ax, ax, indexing="ij")
    pts = np.stack([yy.ravel(), xx.ravel()], 1)
    det = np.empty(len(pts))
    for s in range(0, len(pts), 1_000_000):
        det[s : s + 1_000_000] = _det(lm.jacobian(pts[s : s + 1_000_000]))
    det = det.reshape(yy.shape)
    gen = contourpy.contour_generator(x=ax, y=ax, z=det)
    curves = []
    for line in gen.lines(0.0):
        if len(line) < 40:
            continue
        th = np.stack([line[:, 1], line[:, 0]], 1)  # contourpy gives (x, y)
        if np.hypot(*(th[0] - th[-1])) < 1e-9:
            th = th[:-1]
        th = _refine_on_critical(lm, th)
        J = lm.jacobian(th)
        b = lm.beta(th)
        tr = J[:, 0, 0] + J[:, 1, 1]
        kind = "tangential" if np.median(tr) > 0 else "radial"
        w, V = np.linalg.eigh(0.5 * (J + np.transpose(J, (0, 2, 1))))
        imin = np.argmin(np.abs(w), axis=1)
        e = V[np.arange(len(V)), :, imin]
        for i in range(1, len(e)):  # orient the null vector continuously
            if np.dot(e[i], e[i - 1]) < 0:
                e[i] = -e[i]
        t = np.roll(th, -1, 0) - np.roll(th, 1, 0)
        t /= np.hypot(*t.T)[:, None]
        f = t[:, 0] * e[:, 1] - t[:, 1] * e[:, 0]
        # a cusp is where t is parallel to e: |f| has a sharp minimum (f may or may not change sign
        # because e is oriented along the curve); take local minima of |f| below 0.05
        af = np.abs(f)
        n = len(af)
        # each circular run of |f| < 0.05 holds one cusp, at the run's argmin of |f|
        low = af < 0.05
        cusps = []
        if low.any() and not low.all():
            start = int(np.argmin(low))  # a point outside every run
            run = []
            for k in range(1, n + 1):
                i = (start + k) % n
                if low[i]:
                    run.append(i)
                elif run:
                    j = run[int(np.argmin(af[run]))]
                    if af[j] < 0.01:  # a true cusp reaches |f| ~ 0; grazing noise runs do not
                        cusps.append(j)
                    run = []
        curves.append(
            {"theta": th, "beta": b, "J": J, "e": e, "t": t, "kind": kind, "cusps": sorted(cusps)}
        )
    return curves


def expected_count(curves, pts):
    pts = np.atleast_2d(pts)
    inside = np.zeros(len(pts), int)
    for c in curves:
        inside += _even_odd(c["beta"], pts).astype(int)
    return 1 + 2 * inside


def fold_points(c):
    n = len(c["theta"])
    cu = c["cusps"]
    if len(cu) >= 2:
        idx = []
        for a, b in zip(cu, cu[1:] + [cu[0] + n]):
            for fr in (1 / 3, 2 / 3):
                idx.append(int(round(a + fr * (b - a))) % n)
        return idx
    return [int(round(k * n / 8)) % n for k in range(8)]


def open_fold_problems(scale):
    host = cluster_host_profiles() if scale == "cluster" else galaxy_host_profiles()
    tracer = make_tracer(host)
    case = f"open_fold_{scale}"
    lm0 = LensMap(tracer, Z_SRC)
    curves = find_caustics(lm0, scale)
    theta_e = einstein_radius_numeric(lm0, 30.0 if scale == "cluster" else 3.0)
    fld = CL_FIELD if scale == "cluster" else GAL_FIELD
    orc = CL_ORACLE if scale == "cluster" else GAL_ORACLE
    dc = DeflectionCache(max_entries=8)
    dref = D_REF[scale]
    delta = 1e-2 if scale == "cluster" else 1e-3
    probs = []

    def add(label, beta, meta):
        lm = LensMap(tracer, Z_SRC, cache=dc, name=label)
        meta.update(scale=scale, theta_e=theta_e)
        probs.append(Problem(case, label, lm, np.asarray(beta, float), fld, label, dict(orc), meta))

    for ci, c in enumerate(curves):
        for fi, i in enumerate(fold_points(c)):
            th, J, e = c["theta"][i], c["J"][i], c["e"][i]
            T = J @ c["t"][i]
            nrm = np.array([T[1], -T[0]]) / np.hypot(*T)
            bc = c["beta"][i]
            bp, bm, b0 = lm0.beta(np.stack([th + delta * e, th - delta * e, th]))
            w = (bp + bm - 2 * b0) / delta**2
            n_in = np.sign(np.dot(w, nrm)) * nrm
            n_out_ref = int(expected_count(curves, bc - dref * n_in)[0])
            n_in_ref = int(expected_count(curves, bc + dref * n_in)[0])
            for d in D_FOLD:
                for side, sgn in (("inside", 1.0), ("outside", -1.0)):
                    b = bc + sgn * d * n_in
                    if d < dref:
                        nexp, how = (n_in_ref if sgn > 0 else n_out_ref), "count at D_REF"
                    else:
                        nexp, how = int(expected_count(curves, b)[0]), "polygon"
                    add(
                        f"{case}/c{ci}{c['kind'][0]}_f{fi}_d{d:g}_{side}",
                        b,
                        {
                            "kind": "fold",
                            "caustic": ci,
                            "caustic_kind": c["kind"],
                            "fold_index": fi,
                            "d": d,
                            "side": side,
                            "expected_n": nexp,
                            "expected_how": how,
                            "fold_consistent": bool(n_in_ref == n_out_ref + 2),
                            "theta_crit": th.tolist(),
                            "beta_caustic": bc.tolist(),
                            "n_in": n_in.tolist(),
                        },
                    )
        n = len(c["theta"])
        for ki, i in enumerate(c["cusps"]):
            bc = c["beta"][i]
            k = max(3, n // 100)
            u = 0.5 * (c["beta"][(i - k) % n] + c["beta"][(i + k) % n]) - bc
            u /= np.hypot(*u)
            for d in D_CUSP:
                for side, sgn in (("inside", 1.0), ("outside", -1.0)):
                    b = bc + sgn * d * u
                    add(
                        f"{case}/c{ci}{c['kind'][0]}_cusp{ki}_d{d:g}_{side}",
                        b,
                        {
                            "kind": "cusp",
                            "caustic": ci,
                            "caustic_kind": c["kind"],
                            "cusp_index": ki,
                            "d": d,
                            "side": side,
                            "expected_n": int(expected_count(curves, b)[0]),
                            "expected_how": "polygon (approximate inside a cusp at small d)",
                            "theta_crit": c["theta"][i].tolist(),
                            "beta_caustic": bc.tolist(),
                            "u": u.tolist(),
                        },
                    )
    return probs


# ----------------------------------------------------------------------------- members
def _member_local(centre, half, h):
    return {"box": (centre[0] - half, centre[0] + half, centre[1] - half, centre[1] + half), "h": h}


def member_sweep_problems():
    offs = np.linspace(0.0, 2.0, 7)
    deltas = [(r, math.radians(a)) for r, a in ((0.15, 30.0), (0.30, 150.0), (0.45, 270.0))]
    probs = []
    for iy, oy in enumerate(offs):
        for ix, ox in enumerate(offs):
            m = np.array([16.0 + oy, 0.0 + ox])
            tracer = make_tracer(cluster_host_profiles(), member_profile(m, 0.2, cored=False))
            dc = DeflectionCache(max_entries=8)
            for k, (r, a) in enumerate(deltas):
                img = m + r * np.array([math.sin(a), math.cos(a)])
                label = f"member_sweep/m{iy}{ix}/s{k}"
                lm = LensMap(tracer, Z_SRC, cache=dc, name=label)
                beta = lm.beta(img[None])[0]
                lm.reset_counters()
                orc = dict(CL_ORACLE)
                orc["local"] = [_member_local(m, 2.0, 0.01)]
                probs.append(
                    Problem(
                        "member_sweep",
                        label,
                        lm,
                        beta,
                        CL_FIELD,
                        label,
                        orc,
                        {
                            "scale": "cluster",
                            "member_centre": m.tolist(),
                            "member_theta_e": 0.2,
                            "offset": [float(oy), float(ox)],
                            "placed_image": img.tolist(),
                            "placed_dist": r,
                        },
                    )
                )
    return probs


def member_size_problems(n=10, seed=7301):
    rng = np.random.default_rng(seed)
    m = np.array([16.3, 0.7])
    probs = []
    for cored in (False, True):
        for tm in MEMBER_SIZES:
            tracer = make_tracer(cluster_host_profiles(), member_profile(m, tm, cored=cored))
            dc = DeflectionCache(max_entries=8)
            tag = f"{'core' if cored else 'zc'}{tm:g}"
            u = rng.uniform(size=(n, 2))
            r = 3 * tm * np.sqrt(u[:, 0])
            a = 2 * np.pi * u[:, 1]
            th = m[None] + np.stack([r * np.sin(a), r * np.cos(a)], 1)
            lm_all = LensMap(tracer, Z_SRC)
            betas = lm_all.beta(th)
            orc = dict(CL_ORACLE)
            orc["local"] = [_member_local(m, 3 * tm + 1.0, tm / 20.0)]
            for j in range(n):
                label = f"member_size/{tag}/s{j}"
                lm = LensMap(tracer, Z_SRC, cache=dc, name=label)
                probs.append(
                    Problem(
                        "member_size",
                        label,
                        lm,
                        betas[j],
                        CL_FIELD,
                        label,
                        dict(orc),
                        {
                            "scale": "cluster",
                            "member_centre": m.tolist(),
                            "member_theta_e": tm,
                            "cored": cored,
                            "sampled_theta": th[j].tolist(),
                            "sampled_dist": float(r[j]),
                        },
                    )
                )
    return probs


# ----------------------------------------------------------------------------- edge / control
def field_edge_problems():
    tracer = make_tracer(cluster_host_profiles())
    fld = {"origin": (0.0, 38.0), "size": 100.0}  # x in [-12, 88], y in [-50, 50]
    dc = DeflectionCache(max_entries=8)
    lm0 = LensMap(tracer, Z_SRC)
    probs = []
    for delta in (0.2, 1.0, 2.0, -0.3):
        for k, y in enumerate(np.linspace(-12.0, 12.0, 10)):
            th = np.array([y, -12.0 + delta])
            label = f"field_edge/d{delta:g}/y{k}"
            probs.append(
                Problem(
                    "field_edge",
                    label,
                    LensMap(tracer, Z_SRC, cache=dc, name=label),
                    lm0.beta(th[None])[0],
                    fld,
                    label,
                    dict(CL_ORACLE),
                    {
                        "scale": "cluster",
                        "edge_delta": delta,
                        "placed_image": th.tolist(),
                        "edge": "x = -12",
                    },
                )
            )
    return probs


def smooth_control_problems(seed=7401):
    tracer = make_tracer(cluster_host_profiles())
    dc = DeflectionCache(max_entries=8)
    rng = np.random.default_rng(seed)
    lm0 = LensMap(tracer, Z_SRC)
    th1 = rng.uniform(-50, 50, size=(30, 2))
    u = rng.uniform(size=(30, 2))
    th2 = np.stack(
        [
            25 * np.sqrt(u[:, 0]) * np.sin(2 * np.pi * u[:, 1]),
            25 * np.sqrt(u[:, 0]) * np.cos(2 * np.pi * u[:, 1]),
        ],
        1,
    )
    th = np.concatenate([th1, th2])
    betas = lm0.beta(th)
    probs = []
    for j in range(len(th)):
        label = f"smooth_control/s{j:02d}"
        probs.append(
            Problem(
                "smooth_control",
                label,
                LensMap(tracer, Z_SRC, cache=dc, name=label),
                betas[j],
                CL_FIELD,
                label,
                dict(CL_ORACLE),
                {
                    "scale": "cluster",
                    "sampled_theta": th[j].tolist(),
                    "sampling": "field" if j < 30 else "r<25",
                },
            )
        )
    return probs


# ----------------------------------------------------------------------------- two planes
def two_plane_problems(seed=7501):
    rng = np.random.default_rng(seed)
    z_s = 2.0
    probs = []
    positions = [(0.3, 1.65), (-1.2, -1.1), (1.5, -0.6)]
    for zp in (0.8, 0.3):
        for pi, c in enumerate(positions):
            main = dict(
                mass=al.mp.Isothermal(
                    centre=(0.0, 0.0), ell_comps=(0.1, 0.05), einstein_radius=1.6
                ),
                shear=al.mp.ExternalShear(gamma_1=0.05, gamma_2=-0.03),
            )
            pert = al.mp.IsothermalSph(centre=c, einstein_radius=0.15)
            tracer = al.Tracer(
                galaxies=[
                    al.Galaxy(redshift=0.5, **main),
                    al.Galaxy(redshift=zp, mass=pert),
                    al.Galaxy(redshift=z_s),
                ]
            )
            lm0 = LensMap(tracer, z_s)
            u = rng.uniform(size=(5, 2))
            r = np.where(
                np.arange(5) < 3, 0.5 * np.sqrt(u[:, 0]), np.sqrt(1.0 + (2.2**2 - 1.0) * u[:, 0])
            )
            a = 2 * np.pi * u[:, 1]
            cen = np.where(np.arange(5)[:, None] < 3, np.asarray(c)[None], 0.0)
            th = cen + np.stack([r * np.sin(a), r * np.cos(a)], 1)
            betas = lm0.beta(th)
            for j in range(5):
                label = f"two_plane/z{zp:g}_p{pi}/s{j}"
                probs.append(
                    Problem(
                        "two_plane",
                        label,
                        LensMap(tracer, z_s, name=label),
                        betas[j],
                        GAL_FIELD,
                        label,
                        {"box": (-4.0, 4.0, -4.0, 4.0), "h": 0.01},
                        {
                            "scale": "galaxy",
                            "perturber_z": zp,
                            "perturber_centre": list(c),
                            "perturber_theta_e": 0.15,
                            "sampled_theta": th[j].tolist(),
                            "behind_lens": zp > 0.5,
                        },
                    )
                )
    return probs


# ----------------------------------------------------------------------------- high magnification
def _sample_high_mag(lms, field_, n, seed, mu_min=20.0, batch=4000):
    rng = np.random.default_rng(seed)
    half = 0.5 * field_["size"]
    out = []
    k = 0
    tries = 0
    while len(out) < n and tries < 200:
        tries += 1
        lm = lms[k % len(lms)]
        th = np.asarray(field_["origin"])[None] + rng.uniform(-half, half, size=(batch, 2))
        J = lm.jacobian(th)
        mu = 1.0 / _det(J)
        ok = np.nonzero(np.abs(mu) > mu_min)[0]
        if len(ok):
            i = ok[0]
            out.append((k % len(lms), th[i], float(mu[i])))
            k += 1
    return out


def high_mag_viz_problems(n=30, seed=7601):
    import _datasets_72939f36 as ds

    case = ds.load_case("viz_cluster")
    tracer = case.tracer_from_vector(case.reference_vector)
    fld = cs._cluster_field(case)
    dc = DeflectionCache(max_entries=8)
    zs = [float(z) for z in case.source_redshifts]
    lms = [LensMap(tracer, z) for z in zs]
    probs = []
    for j, (k, th, mu) in enumerate(_sample_high_mag(lms, fld, n, seed)):
        label = f"high_mag_viz/s{j:02d}"
        beta = lms[k].beta(th[None])[0]
        probs.append(
            Problem(
                "high_mag_viz",
                label,
                LensMap(tracer, zs[k], cache=dc, name=label),
                beta,
                fld,
                label,
                {"box": tuple(case.oracle_box), "h": float(case.oracle_h)},
                {
                    "scale": "cluster",
                    "sampled_theta": th.tolist(),
                    "sampled_mu": mu,
                    "redshift": zs[k],
                },
            )
        )
    return probs


def high_mag_pandora_problems(n=8, seed=7701):
    tracer, fams = cs.pandora_tracer_and_families()
    zs = sorted({f["redshift"] for f in fams})
    dc = DeflectionCache(max_entries=8)
    lms = [LensMap(tracer, z) for z in zs]
    probs = []
    oracle = {
        "box": (
            -cs.PANDORA_ORACLE_HALF,
            cs.PANDORA_ORACLE_HALF,
            -cs.PANDORA_ORACLE_HALF,
            cs.PANDORA_ORACLE_HALF,
        ),
        "h": cs.PANDORA_ORACLE_H,
    }
    for j, (k, th, mu) in enumerate(_sample_high_mag(lms, cs.PANDORA_FIELD, n, seed, batch=2000)):
        label = f"high_mag_pandora/s{j:02d}"
        beta = lms[k].beta(th[None])[0]
        probs.append(
            Problem(
                "high_mag_pandora",
                label,
                LensMap(tracer, zs[k], cache=dc, share_across_planes=True, name=label),
                beta,
                cs.PANDORA_FIELD,
                label,
                dict(oracle),
                {
                    "scale": "cluster",
                    "sampled_theta": th.tolist(),
                    "sampled_mu": mu,
                    "redshift": zs[k],
                },
            )
        )
    return probs


# ----------------------------------------------------------------------------- fresh draws
def _relabel(probs, case, scale):
    out = []
    for p in probs:
        lab = p.label.replace(p.case + "/", case + "/", 1)
        p.lensmap.name = lab
        out.append(
            dataclasses.replace(
                p, case=case, label=lab, truth_key=lab, meta={**p.meta, "scale": scale}
            )
        )
    return out


def galaxy_fresh_problems(subhalo=False):
    key = "galaxy_subhalo" if subhalo else "galaxy"
    probs = cs.galaxy_problems(FRESH_COUNTS[key], seed=FRESH_SEEDS[key], subhalo=subhalo)
    return _relabel(probs, f"{key}_fresh", "galaxy")


def cluster_fresh_problems(name, n_prior, n_stress=0):
    import _datasets_72939f36 as ds

    if name == "simple":
        case = cs.simple_case()
        prior = case.draws(n_prior, FRESH_SEEDS["simple_prior"])[1:]
        stress = (
            case.stress_draws(n_stress, FRESH_SEEDS["simple_stress"])[0]
            if n_stress
            else np.zeros((0, len(prior[0])))
        )
    else:
        case = ds.load_case("viz_cluster")
        prior = case.draws(n_prior, FRESH_SEEDS["viz"])[1:]
        stress = np.zeros((0, len(case.reference_vector)))
    draws = [(f"prior{i + 1:02d}", v, i + 1) for i, v in enumerate(prior)]
    draws += [(f"stress{j:02d}", v, -1) for j, v in enumerate(stress)]
    fld = cs._cluster_field(case)
    oracle = {"box": tuple(case.oracle_box), "h": float(case.oracle_h)}
    cname = f"{name}_fresh"
    probs = []
    for tag, vec, bidx in draws:
        tracer = case.tracer_from_vector(vec)
        betas = case.betas(vec, bidx)
        dc = DeflectionCache(max_entries=8)
        for k, (src, z) in enumerate(zip(case.source_names, case.source_redshifts)):
            label = f"{cname}/{tag}/{src}"
            probs.append(
                Problem(
                    cname,
                    label,
                    LensMap(tracer, z, cache=dc, name=label),
                    np.asarray(betas[k], float),
                    fld,
                    label,
                    dict(oracle),
                    {
                        "scale": "cluster",
                        "draw": tag,
                        "source": src,
                        "redshift": z,
                        "vector": [float(x) for x in vec],
                        "set": tag.rstrip("0123456789"),
                    },
                )
            )
    return probs


# ----------------------------------------------------------------------------- registry
BUILDERS = {
    "open_fold_cluster": lambda **k: open_fold_problems("cluster"),
    "open_fold_galaxy": lambda **k: open_fold_problems("galaxy"),
    "member_sweep": lambda **k: member_sweep_problems(),
    "member_size": lambda **k: member_size_problems(**k),
    "field_edge": lambda **k: field_edge_problems(),
    "smooth_control": lambda **k: smooth_control_problems(),
    "two_plane": lambda **k: two_plane_problems(),
    "high_mag_viz": lambda **k: high_mag_viz_problems(**k),
    "high_mag_pandora": lambda **k: high_mag_pandora_problems(**k),
    "galaxy_fresh": lambda **k: galaxy_fresh_problems(False),
    "galaxy_subhalo_fresh": lambda **k: galaxy_fresh_problems(True),
    "simple_fresh": lambda n_prior=FRESH_COUNTS["simple_prior"], n_stress=FRESH_COUNTS["simple_stress"], **k: (
        cluster_fresh_problems("simple", n_prior, n_stress)
    ),
    "viz_cluster_fresh": lambda n_prior=FRESH_COUNTS["viz"], **k: cluster_fresh_problems(
        "viz_cluster", n_prior
    ),
}
TARGETED = tuple(BUILDERS)


def get_targeted(case: str, **opts) -> list[Problem]:
    return BUILDERS[case](**opts)
