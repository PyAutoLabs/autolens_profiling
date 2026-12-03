"""Adversarial test of the proven-faint class (solver_certified_jax.faint_cells) with configurations the property
test's generator (test_faint_jax.py) does not produce.

For every cell classified faint at mu_min, |det A| of the model (backend B = the library to round-off in phase 4) is
evaluated at a barycentric grid (496 points), the vertices, 64 random interior points, and, when the cell contains the
zero-core centre, at 20 radii x 24 angles from 1e-9" to rho around it. A point with |det A| <= 1/mu_min is a
VIOLATION (a point with |mu| >= mu_min in a cell proven faint). Also reported: the smallest |det A| / (1/mu_min) seen.

usage: python faint_attack.py [--cells 3000] [--only NAME]
"""
import argparse
import math
import time

import numpy as np

import autolens as al
from common import SJ, params_of, tables
import jax
import jax.numpy as jnp

ap = argparse.ArgumentParser()
ap.add_argument("--cells", type=int, default=3000)
ap.add_argument("--only", default="")
ap.add_argument("--seed", type=int, default=1)
a, _ = ap.parse_known_args()
rng = np.random.default_rng(a.seed)
BND = SJ.Bounds(tables(), mode="jax", repaired=True)
MUS = (0.1, 0.3, 1.0, 3.0)
NB = 30
LAM = np.array([(1 - i / NB - j / NB, i / NB, j / NB) for i in range(NB + 1) for j in range(NB + 1 - i)])


def sie(c, b, q, ang):
    f = (1 - q) / (1 + q)
    return al.mp.Isothermal(centre=tuple(c), einstein_radius=b, ell_comps=(f * math.sin(2 * math.radians(ang)), f * math.cos(2 * math.radians(ang))))


def sis(c, b):
    return al.mp.IsothermalSph(centre=tuple(c), einstein_radius=b)


def dp0(c, b0, rs):
    return al.mp.dPIEMassB0Sph(centre=tuple(c), ra=0.0, rs=rs, b0=b0)


def dpc(c, b0, ra, rs):
    return al.mp.dPIEMassB0Sph(centre=tuple(c), ra=ra, rs=rs, b0=b0)


def shear(g1, g2):
    return al.mp.ExternalShear(gamma_1=g1, gamma_2=g2)


def on_crit_point(profs, ratio, direction=(0.0, 1.0), r0=0.5, r1=6.0):
    """A point on the tangential critical curve of `profs` along a ray from (0,0) (bisection on det A)."""
    p = params_of(profs)
    u = np.asarray(direction, float) / np.hypot(*direction)
    f = lambda t: float(SJ_det(p, jnp.asarray((t * u)[None]), ratio)[0])
    lo, hi = r0, r1
    flo = f(lo)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if np.sign(f(mid)) == np.sign(flo):
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi) * u


@jax.jit
def SJ_det(params, X, ratio):
    def one(x):
        J = jax.jacfwd(lambda z: z - ratio * SJ.defl_B(params, z[None])[0])(x)
        return J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
    return jax.vmap(one)(X)


@jax.jit
def classify(params, V, ratio, mu):
    sing = SJ.singular_setup(params, BND, {})
    f, parts = SJ.faint_cells(params, BND, sing, V, ratio, mu, return_parts=True)
    return f, parts["code"], parts["Dlo"]


def make_cells(c, n, smin, smax, gap_lo, gap_hi, contain_frac=0.3):
    s = 10 ** rng.uniform(math.log10(smin), math.log10(smax), n)
    R = s / math.sqrt(3)
    th = rng.uniform(0, 2 * np.pi, n)
    contain = rng.uniform(size=n) < contain_frac
    gap = 10 ** rng.uniform(math.log10(gap_lo), math.log10(gap_hi), n)
    phi = rng.uniform(0, 2 * np.pi, n)
    dist = np.where(contain, 0.0, R + gap)
    g = np.asarray(c) + dist[:, None] * np.stack([np.sin(phi), np.cos(phi)], 1)
    V = g[:, None] + R[:, None, None] * np.stack([np.stack([np.sin(th + k * 2 * np.pi / 3), np.cos(th + k * 2 * np.pi / 3)], 1) for k in range(3)], 1)
    if contain.any():
        lam = rng.dirichlet([1, 1, 1], contain.sum())
        on_v = rng.uniform(size=contain.sum()) < 0.1
        lam[on_v] = np.eye(3)[rng.integers(0, 3, on_v.sum())]
        V[contain] += (np.asarray(c) - np.einsum("nk,nkd->nd", lam, V[contain]))[:, None, :]
    return V


def inside(V, P):
    a, b, c = V[0], V[1], V[2]
    cr = lambda u, v: (v[0] - u[0]) * (P[:, 1] - u[1]) - (v[1] - u[1]) * (P[:, 0] - u[0])
    s1, s2, s3 = cr(a, b), cr(b, c), cr(c, a)
    return ((s1 >= 0) & (s2 >= 0) & (s3 >= 0)) | ((s1 <= 0) & (s2 <= 0) & (s3 <= 0))


def check(name, profs, ratio, centres, n, smin=1e-3, smax=0.05, gap_lo=1e-4, gap_hi=0.5, contain_frac=0.3):
    params = params_of(profs)
    V = np.concatenate([make_cells(c, n // len(centres), smin, smax, gap_lo, gap_hi, contain_frac) for c in centres])
    res = {}
    for mu in MUS:
        f, code, Dlo = [np.asarray(v) for v in classify(params, jnp.asarray(V), ratio, mu)]
        idx = np.nonzero(f)[0]
        viol, worst, worst_cell = 0, np.inf, None
        for i0 in range(0, len(idx), 200):
            ii = idx[i0:i0 + 200]
            P, own = [], []
            for i in ii:
                pts = [LAM @ V[i], V[i], rng.dirichlet([1, 1, 1], 64) @ V[i]]
                for c in centres:
                    if inside(V[i], np.asarray(c)[None])[0]:
                        rho = np.sqrt(((V[i] - V[i].mean(0)) ** 2).sum(1)).max()
                        rr = np.repeat(10 ** np.linspace(-9, math.log10(2 * rho), 20), 24)
                        tt = np.tile(np.linspace(0, 2 * np.pi, 24, endpoint=False), 20)
                        Q = np.asarray(c) + rr[:, None] * np.stack([np.sin(tt), np.cos(tt)], 1)
                        pts.append(Q[inside(V[i], Q)])
                Pi = np.concatenate(pts)
                P.append(Pi); own.append(np.full(len(Pi), i))
            P, own = np.concatenate(P), np.concatenate(own)
            # a zero-core centre itself is not a point of the exact lens map (alpha_p undefined there; the implemented
            # alpha_p is 0 with zero gradient): drop points exactly on one
            zc = np.concatenate([np.asarray(params["sis"]["c"]), np.asarray(params["sie"]["c"]),
                                 np.asarray(params["dpie"]["c"])[np.asarray(params["dpie"]["ra"]) == 0]]).reshape(-1, 2)
            if len(zc):
                keep = np.hypot(P[:, None, 0] - zc[None, :, 0], P[:, None, 1] - zc[None, :, 1]).min(1) > 0
                P, own = P[keep], own[keep]
            d = np.abs(np.asarray(SJ_det(params, jnp.asarray(P), ratio)))
            ok = np.isfinite(d)
            r_ = d[ok] * mu
            if r_.size and r_.min() < worst:
                k = np.argmin(np.where(ok, d, np.inf))
                worst, worst_cell = float(r_.min()), (V[own[k]].tolist(), P[k].tolist(), float(d[k]))
            viol += int((ok & (d * mu <= 1.0)).sum())
        res[mu] = (len(idx), viol, worst)
        if viol:
            print(f"   VIOLATION example mu {mu}: cell {worst_cell[0]} point {worst_cell[1]} |det| {worst_cell[2]:.6g}")
    print(f"{name:58s} cells {len(V):5d} | " + " | ".join(f"mu {m:g}: faint {res[m][0]:5d} viol {res[m][1]} min {res[m][2]:.4f}" for m in MUS),
          flush=True)
    return res


CONFIGS = []


def cfg(f):
    CONFIGS.append(f)
    return f


@cfg
def two_sis_close():
    """two zero-core centres closer than the cell size, subhalo pair near the host's critical curve"""
    host = [sie((0, 0), 1.5, 0.7, 30), shear(0.05, -0.03)]
    out = []
    for sep in (2e-3, 6e-3, 2e-2):
        c1 = np.array([1.45, 0.3]); c2 = c1 + sep * np.array([0.6, 0.8])
        profs = host + [sis(c1, 0.03), sis(c2, 0.01)]
        out.append((f"two SIS {sep:g}\" apart", profs, 1.0, [c1, c2]))
    for sep in (3e-3, 1e-2):
        c1 = np.array([10.0, 4.0]); c2 = c1 + sep * np.array([1, 0])
        profs = [dpc((0, 0), 18.0, 3.0, 150.0), shear(0.05, 0.02), dp0(c1, 0.4, 5.0), dp0(c2, 0.05, 5.0)]
        out.append((f"two zero-core dPIE {sep:g}\" apart (cluster)", profs, 0.8, [c1, c2]))
    return out


@cfg
def cored_in_cell():
    """a cored dPIE with a tiny core inside / beside the cell of a zero-core member"""
    out = []
    for ra in (1e-4, 1e-3, 1e-2):
        c1 = np.array([10.0, 4.0]); c2 = c1 + np.array([0.004, -0.002])
        profs = [dpc((0, 0), 18.0, 3.0, 150.0), shear(0.05, 0.02), dp0(c1, 0.3, 5.0), dpc(c2, 0.3, ra, 5.0)]
        out.append((f"cored dPIE ra {ra:g} 0.0045\" from a zero-core member", profs, 0.9, [c1]))
    return out


@cfg
def subhalo_on_critical():
    """SIS / zero-core dPIE subhalo centred exactly on the critical curve of the rest (det A_rest = 0 at the centre)"""
    out = []
    host = [sie((0, 0), 1.6, 0.6, 20), shear(0.08, 0.04)]
    for r in (0.6, 1.0):
        cc = on_crit_point(host, r, direction=(0.3, 1.0))
        for b in (1e-3, 1e-2, 0.1):
            out.append((f"SIS b {b:g} on host crit (r {r:g})", host + [sis(cc, b)], r, [cc]))
        out.append((f"zero-core dPIE b0 0.03 rs 0.05 on host crit (r {r:g})", host + [dp0(cc, 0.03, 0.05)], r, [cc]))
    return out


@cfg
def extreme_q():
    out = []
    for q in (0.05, 0.1, 0.2):
        out.append((f"SIE q {q:g} alone + shear 0.1 (p is the SIE)", [sie((0, 0), 1.2, q, 35), shear(0.1, -0.05)], 0.9, [np.zeros(2)]))
        host = [sie((0, 0), 1.2, q, 35), shear(0.05, 0.0)]
        cc = on_crit_point(host, 1.0, direction=(0.2, 1.0), r0=0.05, r1=8.0)
        out.append((f"SIS 0.02 on crit of SIE q {q:g}", host + [sis(cc, 0.02)], 1.0, [cc]))
    out.append(("SIE q 0.999995 (series branch) + shear", [sie((0, 0), 1.2, 0.999995, 35), shear(0.1, -0.05)], 0.9, [np.zeros(2)]))
    return out


@cfg
def big_shear_and_ratio():
    out = []
    for g in (0.3, 0.6):
        out.append((f"SIE + shear {g:g} + SIS sub", [sie((0, 0), 1.0, 0.7, 10), shear(g, 0.0), sis((0.9, 0.5), 0.05)], 1.0,
                    [np.zeros(2), np.array([0.9, 0.5])]))
    for r in (0.05, 0.25, 1.6, 3.0):
        host = [sie((0, 0), 1.0, 0.7, 10), shear(0.05, 0.02)]
        cc = on_crit_point(host, r, direction=(1.0, 0.4), r0=0.02, r1=8.0) if r > 0.3 else np.array([0.6, 0.2])
        out.append((f"distance ratio r {r:g}, SIS 0.02 at {np.round(cc, 3).tolist()}", host + [sis(cc, 0.02)], r, [cc, np.zeros(2)]))
    return out


@cfg
def nearest_not_dominant():
    """nearest zero-core centre is a tiny SIS; a much heavier zero-core dPIE sits just beyond it"""
    out = []
    c_small = np.array([10.0, 4.0])
    for off in (0.003, 0.01, 0.03):
        c_big = c_small + np.array([off, 0.0])
        profs = [dpc((0, 0), 18.0, 3.0, 150.0), shear(0.05, 0.02), sis(c_small, 1e-4), dp0(c_big, 1.0, 5.0)]
        out.append((f"tiny SIS nearest, dPIE b0 1 at {off:g}\"", profs, 0.9, [c_small]))
    return out


@cfg
def small_rs_member():
    """zero-core dPIE with truncation radius smaller than the cell (point-mass like beyond rs)"""
    out = []
    for rs in (1e-3, 5e-3, 0.02):
        c1 = np.array([10.0, 4.0])
        out.append((f"zero-core dPIE b0 0.2 rs {rs:g}", [dpc((0, 0), 18.0, 3.0, 150.0), shear(0.05, 0.02), dp0(c1, 0.2, rs)], 0.9, [c1]))
    return out


@cfg
def nfw_and_member():
    out = []
    c1 = np.array([1.0, 0.5])
    for off in (0.002, 0.02):
        profs = [al.mp.NFWSph(centre=tuple(c1 + np.array([off, 0])), kappa_s=0.3, scale_radius=5.0), sis(c1, 0.05), shear(0.05, 0)]
        out.append((f"NFW centre {off:g}\" from an SIS", profs, 1.0, [c1]))
    return out


if __name__ == "__main__":
    t0 = time.time()
    tot = {m: [0, 0, np.inf] for m in MUS}
    for f in CONFIGS:
        if a.only and a.only not in f.__name__:
            continue
        print(f"--- {f.__name__}: {f.__doc__.strip() if f.__doc__ else ''}", flush=True)
        for name, profs, ratio, centres in f():
            for gl, gh, sm in ((1e-4, 0.5, 0.05), (1e-5, 0.02, 0.01)):
                r = check(f"{name} [gap {gl:g}-{gh:g}, s<={sm:g}]", profs, ratio, centres, a.cells, smax=sm, gap_lo=gl, gap_hi=gh)
                for m in MUS:
                    tot[m][0] += r[m][0]; tot[m][1] += r[m][1]; tot[m][2] = min(tot[m][2], r[m][2])
    print("TOTAL " + " | ".join(f"mu {m:g}: faint {v[0]} violations {v[1]} min ratio {v[2]:.4f}" for m, v in tot.items()),
          f"({time.time() - t0:.0f}s)")
