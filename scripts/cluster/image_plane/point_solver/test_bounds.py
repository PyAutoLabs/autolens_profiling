"""Randomised property tests of bounds.py against the IMPLEMENTED (library) deflections.

usage: python test_bounds.py [--n-tri N] [--n-pts N] [--quick]

Per family, for random parameter draws (plus the actual profiles of the five test cases):
1. triangles: random shapes (half equilateral, half random), sizes log-uniform 0.01"..2",
   centroid offsets log-uniform 1e-4"..50" from the centre or containing the centre (25 %).
   True max interpolation error = max over a dense barycentric sample (325 lattice + 200 random
   points) of |alpha(x) - sum_i lambda_i alpha(v_i)| with the library's deflection of that
   profile alone. Asserted: true <= bound for the full bound (min(C2, C1, C0)) and for each
   component separately. The bound uses the EXACT distance range [d, D] of the triangle.
   Also counted (not asserted): violations of the "pointwise" ablation (M at r = d, no envelope).
2. points: sup_u |D^2 alpha[u,u]| (5-point FD), ||D alpha|| (4th-order FD) and |alpha| at random
   points against M_env, L_env and A_env at that radius (relative FD tolerance 1e-5).
Writes results/bounds_property_tests.json and prints a table. Exit code 1 on any violation.
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import argparse
import json
import math
import sys
import time

import numpy as np

import autolens as al

import bounds as B
import cases as cs

RNG = np.random.default_rng(20261128)


def defl(profile, pts):
    return np.asarray(
        profile.deflections_yx_2d_from(grid=al.Grid2DIrregular(np.asarray(pts, float))), float
    )


def circumradius(V):
    a = np.linalg.norm(V[:, 1] - V[:, 2], axis=1)
    b = np.linalg.norm(V[:, 0] - V[:, 2], axis=1)
    c = np.linalg.norm(V[:, 0] - V[:, 1], axis=1)
    e1, e2 = V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]
    area = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    return a * b * c / (4 * area), np.maximum(np.maximum(a, b), c)


def seg_dist(p, a, b):
    ab = b - a
    t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-300), 0, 1)
    return np.hypot(*(p - (a + t[:, None] * ab)).T)


def tri_dist(V, p):
    p = np.broadcast_to(p, (len(V), 2))
    a, b, c = V[:, 0], V[:, 1], V[:, 2]
    cr = lambda u, v: u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    s1, s2, s3 = cr(b - a, p - a), cr(c - b, p - b), cr(a - c, p - c)
    inside = ((s1 >= 0) & (s2 >= 0) & (s3 >= 0)) | ((s1 <= 0) & (s2 <= 0) & (s3 <= 0))
    d = np.minimum(np.minimum(seg_dist(p, a, b), seg_dist(p, b, c)), seg_dist(p, c, a))
    return np.where(inside, 0.0, d)


def random_triangles(centre, n):
    size = 10 ** RNG.uniform(-2, math.log10(2.0), n)
    equi = RNG.uniform(size=n) < 0.5
    ang0 = RNG.uniform(0, 2 * np.pi, n)
    V = np.empty((n, 3, 2))
    for k in range(3):
        a = ang0 + k * 2 * np.pi / 3
        V[:, k] = np.stack([np.sin(a), np.cos(a)], 1) / math.sqrt(3)
    rnd = RNG.uniform(-0.8, 0.8, (n, 3, 2))
    V = np.where(equi[:, None, None], V, rnd)
    R0, _ = circumradius(V)
    bad = ~np.isfinite(R0) | (R0 > 20)
    V[bad] = V[~bad][0]
    lmax0 = circumradius(V)[1]
    V = V / lmax0[:, None, None] * size[:, None, None]
    V -= V.mean(axis=1, keepdims=True)
    contain = RNG.uniform(size=n) < 0.25
    lam = RNG.dirichlet(np.ones(3), n)
    off_in = -(lam[:, :, None] * V).sum(1)  # centre at a random interior point
    dist = 10 ** RNG.uniform(-4, math.log10(50.0), n)
    th = RNG.uniform(0, 2 * np.pi, n)
    off_out = dist[:, None] * np.stack([np.sin(th), np.cos(th)], 1)
    off = np.where(contain[:, None], off_in, off_out)
    return V + (centre + off)[:, None, :]


def bary_points(nsub=24, nrand=200):
    pts = []
    for i in range(nsub + 1):
        for j in range(nsub + 1 - i):
            pts.append([i / nsub, j / nsub, 1 - (i + j) / nsub])
    lam = np.array(pts)
    return np.concatenate([lam, RNG.dirichlet(np.ones(3), nrand)])


LAM = bary_points()


def triangle_test(profile, pb, n):
    V = random_triangles(pb.centre, n)
    R, lmax = circumradius(V)
    d = tri_dist(V, pb.centre)
    D = np.max(np.hypot(*(V - pb.centre).transpose(2, 0, 1)), axis=1)
    aV = defl(profile, V.reshape(-1, 2)).reshape(n, 3, 2)
    X = np.einsum("pk,nkd->npd", LAM, V)
    aX = defl(profile, X.reshape(-1, 2)).reshape(n, len(LAM), 2)
    lin = np.einsum("pk,nkd->npd", LAM, aV)
    err = np.hypot(*(aX - lin).transpose(2, 0, 1))
    err = np.where(np.isfinite(err), err, np.nan)
    true = np.nanmax(err, axis=1)
    out = {}
    # implementation noise of the library deflection (bounds.ProfileBound.noise) at the sampled points
    rmin = np.minimum(
        np.hypot(*(X - pb.centre).transpose(2, 0, 1)).min(axis=1),
        np.hypot(*(V - pb.centre).transpose(2, 0, 1)).min(axis=1),
    )
    tol = 2 * pb.noise(rmin) + 1e-13 * (1 + np.nanmax(np.abs(aX), axis=(1, 2)))
    for mode in ("full", "c2", "c2c0", "pointwise"):
        bnd = pb.eps(d, D, R, lmax, mode=mode)
        viol = true > bnd + tol
        out[mode] = {
            "violations": int(np.sum(viol)),
            "worst_true_over_bound": float(np.nanmax(true / np.maximum(bnd, 1e-300))),
        }
        if mode == "full":
            ok = true > 1e-13
            ratio = bnd[ok] / true[ok]
            out["tightness"] = (
                {
                    q: float(np.percentile(ratio, p))
                    for q, p in (("min", 0), ("p05", 5), ("median", 50), ("p95", 95))
                }
                if ratio.size
                else {}
            )
            if np.any(viol):
                k = int(np.argmax(true / np.maximum(bnd, 1e-300)))
                out["worst_case"] = {
                    "vertices": V[k].tolist(),
                    "true": float(true[k]),
                    "bound": float(bnd[k]),
                    "d": float(d[k]),
                    "D": float(D[k]),
                    "R": float(R[k]),
                }
    c1 = pb.L_env(d) * lmax
    c0 = 2 * pb.A_env(d, D)
    c2 = pb.M_env(d) * R * R / 2
    for nm, b in (("C2_only", c2), ("C1_only", c1), ("C0_only", c0)):
        out[nm] = int(np.sum(true > b + tol))
    which = np.argmin(np.stack([c2, c1, c0]), axis=0)
    out["active_term_counts"] = {
        "C2": int(np.sum(which == 0)),
        "C1": int(np.sum(which == 1)),
        "C0": int(np.sum(which == 2)),
    }
    out["n"] = n
    out["n_containing_centre"] = int(np.sum(d == 0))
    return out


def d2sup_fd(profile, X, h):
    dirs = np.array(
        [
            [1.0, 0.0],
            [math.sin(math.pi / 3), math.cos(math.pi / 3)],
            [math.sin(2 * math.pi / 3), math.cos(2 * math.pi / 3)],
        ]
    )
    a0 = defl(profile, X)
    sec = []
    for u in dirs:
        st = [defl(profile, X + k * h[:, None] * u) for k in (-2, -1, 1, 2)]
        sec.append((-st[0] + 16 * st[1] - 30 * a0 + 16 * st[2] - st[3]) / (12 * h[:, None] ** 2))
    Amat = np.array([[u[0] ** 2, 2 * u[0] * u[1], u[1] ** 2] for u in dirs])
    T = np.einsum("ij,jnk->ink", np.linalg.inv(Amat), np.stack(sec))
    best = np.zeros(len(X))
    for psi in np.linspace(0, np.pi, 720, endpoint=False):
        uy, ux = math.sin(psi), math.cos(psi)
        v = T[0] * uy * uy + 2 * T[1] * uy * ux + T[2] * ux * ux
        best = np.maximum(best, np.hypot(v[:, 0], v[:, 1]))
    J = []
    for u in (np.array([1.0, 0.0]), np.array([0.0, 1.0])):
        st = [defl(profile, X + k * h[:, None] * u) for k in (-2, -1, 1, 2)]
        J.append((st[0] - 8 * st[1] + 8 * st[2] - st[3]) / (12 * h[:, None]))
    L = np.linalg.norm(np.stack(J, -1), ord=2, axis=(1, 2))
    return best, L, np.hypot(*a0.T)


def point_test(profile, pb, n):
    r = 10 ** RNG.uniform(-3, math.log10(60.0), n)
    th = RNG.uniform(0, 2 * np.pi, n)
    X = pb.centre + r[:, None] * np.stack([np.sin(th), np.cos(th)], 1)
    h = np.minimum(1e-3 * r, 1e-2)
    M, L, A = d2sup_fd(profile, X, h)
    Mb, Lb, Ab = pb.M_env(r), pb.L_env(r), pb.A_env(r, r)
    nz = pb.noise(np.maximum(r - 2 * h, 1e-300))
    fdtol = {"M": 8 * nz / h**2, "L": 2 * nz / h, "A": nz}
    rel = 1e-5
    out = {"n": n}
    for nm, v, b in (("M", M, Mb), ("L", L, Lb), ("A", A, Ab)):
        ok = np.isfinite(v)
        out[nm + "_violations"] = int(np.sum(ok & (v > b * (1 + rel) + fdtol[nm] + 1e-12)))
        out[nm + "_tightness_median"] = (
            float(np.median((b / np.maximum(v, 1e-300))[ok & (v > 1e-12)]))
            if np.any(ok & (v > 1e-12))
            else None
        )
    return out


def kernel_check():
    """Closed-form P = a'', a' = kappa - gamma against mpmath derivatives of a(r) (40 digits), and the
    library's NFW / dPIE deflection noise against the bounds.ProfileBound.noise model."""
    import mpmath as mp

    mp.mp.dps = 40
    out = {"nfw": [], "dpie": [], "noise": []}

    def a_nfw(X):
        X = mp.mpf(X)
        f = mp.acosh(1 / X) / mp.sqrt(1 - X * X) if X < 1 else mp.acos(1 / X) / mp.sqrt(X * X - 1)
        return 4 * (mp.log(X / 2) + f) / X

    worst = 0.0
    for x in 10 ** np.linspace(-6, 3.5, 25):
        if abs(x - 1) < 1e-3:
            continue
        a, kap, dk, gam = B.nfw_unit_parts(np.array([x]))[:, 0]
        e1 = abs((kap - gam) - float(mp.diff(a_nfw, x))) / abs(float(mp.diff(a_nfw, x)))
        e2 = abs((2 * dk + 2 * gam / x) - float(mp.diff(a_nfw, x, 2))) / abs(
            float(mp.diff(a_nfw, x, 2))
        )
        worst = max(worst, e1, e2)
    out["nfw"] = {"max_rel_err_a1_a2": worst}

    worst = 0.0
    for ratio in (0.0, 0.01, 0.3, 0.8):

        def a_dp(R, c=ratio):
            R = mp.mpf(R)
            c = mp.mpf(c)
            return (mp.sqrt(R * R + c * c) - c - mp.sqrt(R * R + 1) + 1) / R / (1 - c)

        for x in 10 ** np.linspace(-5, 3.5, 18):
            a, kap, dk, gam = B.dpie_parts(np.array([x]), ratio, 1.0, 1.0)
            d1 = float(mp.diff(a_dp, x))
            d2 = float(mp.diff(a_dp, x, 2))
            av = abs(
                float(a_dp(x))
            )  # derivatives cross zero: normalise by a/x and a/x^2 (+ the derivative)
            e = max(
                abs(float(a_dp(x)) - a[0]) / av,
                abs((kap - gam)[0] - d1) / (abs(d1) + av / x),
                abs((2 * dk + 2 * gam / x)[0] - d2) / (abs(d2) + av / x**2),
            )
            worst = max(worst, e)
    out["dpie"] = {"max_rel_err_a_a1_a2": worst}

    # measured implementation noise vs model
    nfw = al.mp.NFWSph(centre=(0.0, 0.0), kappa_s=0.25, scale_radius=100.0)
    pb = B.bound_for_profile(nfw)
    rows = []
    for x in 10 ** np.linspace(-5.9, 1, 15):
        r = x * 100
        th = RNG.uniform(0, 2 * np.pi, 50)
        pts = r * np.stack([np.sin(th), np.cos(th)], 1)
        lib = np.hypot(*defl(nfw, pts).T)
        ex = float(a_nfw(x)) * 25.0
        rows.append(
            {
                "x": float(x),
                "measured": float(np.abs(lib - ex).max()),
                "model": float(pb.noise(np.array([r]))[0]),
            }
        )
    out["noise"] = rows
    out["noise_violations"] = int(sum(rw["measured"] > rw["model"] for rw in rows))
    return out


def random_profiles(quick):
    k = 3 if quick else 6
    c = lambda: (float(RNG.uniform(-5, 5)), float(RNG.uniform(-5, 5)))
    fams = {
        "IsothermalSph": [
            al.mp.IsothermalSph(centre=c(), einstein_radius=float(10 ** RNG.uniform(-1.7, 0.3)))
            for _ in range(k)
        ],
        "dPIEMassB0Sph zero-core": [
            al.mp.dPIEMassB0Sph(
                centre=c(),
                ra=0.0,
                rs=float(10 ** RNG.uniform(-1.3, 1.5)),
                b0=float(10 ** RNG.uniform(-1.7, 1.1)),
            )
            for _ in range(k)
        ],
        "dPIEMassB0Sph cored": [],
        "dPIEMassSph (Lenstool)": [
            al.mp.dPIEMassSph(
                centre=c(),
                sigma=float(RNG.uniform(80, 700)),
                r_core=float(RNG.choice([0.0, 0.0, 0.05, 0.5])),
                r_cut=float(10 ** RNG.uniform(-1, 1.5)),
                redshift_object=0.3,
                redshift_source=2.0,
            )
            for _ in range(k)
        ],
        "NFWSph": [
            al.mp.NFWSph(
                centre=c(),
                kappa_s=float(RNG.uniform(0.05, 0.5)),
                scale_radius=float(10 ** RNG.uniform(-0.5, 2.2)),
            )
            for _ in range(k)
        ],
        "Isothermal (SIE)": [],
        "ExternalShear": [
            al.mp.ExternalShear(
                gamma_1=float(RNG.uniform(-0.1, 0.1)), gamma_2=float(RNG.uniform(-0.1, 0.1))
            )
            for _ in range(2)
        ],
    }
    for _ in range(k):
        rs = float(10 ** RNG.uniform(-1, 1.5))
        fams["dPIEMassB0Sph cored"].append(
            al.mp.dPIEMassB0Sph(
                centre=c(),
                ra=float(rs * 10 ** RNG.uniform(-3, -0.15)),
                rs=rs,
                b0=float(10 ** RNG.uniform(-1.5, 0.5)),
            )
        )
    for q in [0.2, 0.5, 0.8, 0.99] if quick else [0.2, 0.3, 0.5, 0.7, 0.8, 0.95, 0.999]:
        e = (1 - q) / (1 + q)
        phi = RNG.uniform(0, np.pi)
        fams["Isothermal (SIE)"].append(
            al.mp.Isothermal(
                centre=c(),
                ell_comps=(float(e * math.sin(2 * phi)), float(e * math.cos(2 * phi))),
                einstein_radius=float(10 ** RNG.uniform(-1, 0.4)),
            )
        )
    return fams


def case_profiles():
    """The actual profiles of the five cases (pandora: the 3 strongest, 3 smallest-rs members and the NFW)."""
    out = {}
    for case in ("galaxy", "galaxy_subhalo", "simple", "viz_cluster", "pandora"):
        probs = cs.get_problems(case, n=1 if case != "galaxy_subhalo" else 2)
        seen = []
        for p in probs[:2]:
            for prof, _ in B.mass_profiles(p.lensmap):
                seen.append(prof)
        if case == "pandora":
            dp = [s for s in seen if type(s).__name__ == "dPIEMassSph"]
            dp_b = sorted(dp, key=lambda s: -s.b0)[:3]
            dp_s = sorted(dp, key=lambda s: s.rs)[:3]
            seen = dp_b + dp_s + [s for s in seen if "NFW" in type(s).__name__][:1]
        uniq, keys = [], set()
        for s in seen:
            k = (
                type(s).__name__,
                tuple(np.round(np.asarray(getattr(s, "centre", (0, 0)), float), 6)),
            )
            if k not in keys:
                keys.add(k)
                uniq.append(s)
        out[case] = uniq[:14]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-tri", type=int, default=600)
    ap.add_argument("--n-pts", type=int, default=400)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    kc = kernel_check()
    print(
        f"kernel check: NFW a',a'' max rel err {kc['nfw']['max_rel_err_a1_a2']:.2e}; dPIE a,a',a'' "
        f"{kc['dpie']['max_rel_err_a_a1_a2']:.2e}; NFW noise model violations {kc['noise_violations']}/{len(kc['noise'])}"
    )
    rows = []
    groups = random_profiles(a.quick)
    cp = case_profiles()
    for case, profs in cp.items():
        groups[f"case:{case}"] = profs
    for fam, profs in groups.items():
        for prof in profs:
            pb = B.bound_for_profile(prof)
            rec = {
                "family": fam,
                "class": type(prof).__name__,
                "status": pb.status,
                "params": {
                    k: (float(v) if np.isscalar(v) else [float(x) for x in v])
                    for k, v in vars(prof).items()
                    if isinstance(v, (int, float))
                    or (isinstance(v, tuple) and all(isinstance(x, (int, float)) for x in v))
                },
            }
            if pb.status == "none":
                rec["refused"] = pb.note
                rows.append(rec)
                continue
            ntri = a.n_tri if fam.startswith("case:") is False else max(a.n_tri // 3, 100)
            rec["triangles"] = triangle_test(prof, pb, ntri)
            if pb.kind != "shear":
                rec["points"] = point_test(
                    prof, pb, a.n_pts if not fam.startswith("case:") else a.n_pts // 4
                )
            rows.append(rec)
            tt = rec["triangles"]
            print(
                f"{fam:<26} {type(prof).__name__:<16} tri {tt['n']:4d} (centre in {tt['n_containing_centre']:3d}) "
                f"viol full {tt['full']['violations']} c2 {tt['c2']['violations']} c2c0 {tt['c2c0']['violations']} "
                f"pointwise {tt['pointwise']['violations']} | tight {tt.get('tightness', {}).get('median', float('nan')):.3g} "
                f"(min {tt.get('tightness', {}).get('min', float('nan')):.3g}) | pts viol "
                f"{[rec.get('points', {}).get(k + '_violations') for k in 'MLA']}",
                flush=True,
            )
    # aggregate per family
    agg = {}
    for r in rows:
        if "triangles" not in r:
            continue
        g = agg.setdefault(
            r["family"],
            {
                "profiles": 0,
                "triangles": 0,
                "violations_full": 0,
                "violations_c2": 0,
                "violations_c2c0": 0,
                "violations_pointwise_ablation": 0,
                "point_violations": 0,
                "tightness_medians": [],
                "tightness_min": np.inf,
                "status": r["status"],
            },
        )
        t = r["triangles"]
        g["profiles"] += 1
        g["triangles"] += t["n"]
        g["violations_full"] += t["full"]["violations"]
        g["violations_c2"] += t["c2"]["violations"]
        g["violations_c2c0"] += t["c2c0"]["violations"]
        g["violations_pointwise_ablation"] += t["pointwise"]["violations"]
        g["point_violations"] += sum(r.get("points", {}).get(k + "_violations", 0) for k in "MLA")
        if t.get("tightness"):
            g["tightness_medians"].append(t["tightness"]["median"])
            g["tightness_min"] = min(g["tightness_min"], t["tightness"]["min"])
    for g in agg.values():
        g["tightness_median_of_medians"] = (
            float(np.median(g["tightness_medians"])) if g["tightness_medians"] else None
        )
        g["tightness_min"] = (
            None if not np.isfinite(g["tightness_min"]) else float(g["tightness_min"])
        )
        del g["tightness_medians"]
    out = {
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "n_tri": a.n_tri,
        "n_pts": a.n_pts,
        "wall_s": time.time() - t0,
        "kernel_check": kc,
        "summary": agg,
        "rows": rows,
    }
    (cs.RESULTS / "bounds_property_tests.json").write_text(json.dumps(out, indent=1, default=float))
    print(
        "\nfamily                     profiles triangles  viol(full) viol(c2) viol(c2c0) viol(pointwise-ablation) pts-viol  tight-median  tight-min"
    )
    bad = 0
    for f, g in agg.items():
        bad += (
            g["violations_full"] + g["violations_c2"] + g["violations_c2c0"] + g["point_violations"]
        )
        print(
            f"{f:<26} {g['profiles']:8d} {g['triangles']:9d} {g['violations_full']:11d} {g['violations_c2']:8d} "
            f"{g['violations_c2c0']:10d} {g['violations_pointwise_ablation']:24d} {g['point_violations']:8d} "
            f"{g['tightness_median_of_medians'] if g['tightness_median_of_medians'] is not None else float('nan'):13.3g} "
            f"{g['tightness_min'] if g['tightness_min'] is not None else float('nan'):10.3g}"
        )
    bad += (
        kc["noise_violations"]
        + int(kc["nfw"]["max_rel_err_a1_a2"] > 1e-8)
        + int(kc["dpie"]["max_rel_err_a_a1_a2"] > 1e-8)
    )
    print(f"TOTAL VIOLATIONS (valid modes): {bad}   ({time.time() - t0:.0f} s)")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
