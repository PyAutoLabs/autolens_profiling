"""Tests for the elliptical dPIE (scripts/pie_elliptical.py and its hooks in solver_certified_jax.py), 2026-11-30.

usage: python test_elliptical.py deflection          backend B vs library vs mpmath (K&K log form, 60 digits)
       python test_elliptical.py tables [--n 400000] the PIE m / l tables vs exact derivatives at random off-node points
       python test_elliptical.py property [--n-tri 500] [--models 40]
                                                       bound property test (random triangles, 30 % containing a centre)
       python test_elliptical.py identity              existing families: defl_B / eps_parts unchanged by the hooks

Writes results/elliptical_<test>.json and appends a line to results/_progress_elliptical.md.
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import argparse
import json
import math
import subprocess
import time

import numpy as np

import solver_certified_jax as SJ
import pie_elliptical as PE
import jax
import jax.numpy as jnp

import autolens as al
import cases as cs

PROG = cs.RESULTS / "_progress_elliptical.md"


def progress(msg):
    head = subprocess.run(
        ["git", "-C", __import__("_paths").GALAXY_REPO, "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    with open(PROG, "a") as fh:
        fh.write(f"- {time.strftime('%Y-%m-%d %H:%M')} [PyAutoGalaxy {head}] {msg}\n")


def lib_defl(prof, pts):
    with np.errstate(all="ignore"):
        return np.asarray(
            prof.deflections_yx_2d_from(grid=al.Grid2DIrregular(np.asarray(pts, float))), float
        )


def B_defl(prof_list, pts):
    par = jax.tree_util.tree_map(jnp.asarray, SJ.params_from_profiles(prof_list, xp=np))
    return np.asarray(SJ.defl_B(par, jnp.asarray(np.asarray(pts, float))))


def ell_from(q, ang):
    fac = (1 - q) / (1 + q)
    return (fac * math.sin(2 * math.radians(ang)), fac * math.cos(2 * math.radians(ang)))


def random_edpie(rng, kind=None, q=None, centre=None):
    kind = kind or rng.choice(["zero", "cored", "nearcut", "tiny"])
    q = float(rng.uniform(0.2, 0.999)) if q is None else q
    ang = float(rng.uniform(-90, 180))
    c = tuple(rng.uniform(-3, 3, 2)) if centre is None else centre
    rs = float(10 ** rng.uniform(-1, 2.3))
    ra = {
        "zero": 0.0,
        "cored": rs * float(10 ** rng.uniform(-3, math.log10(0.5))),
        "nearcut": rs * float(rng.uniform(0.5, 0.95)),
        "tiny": rs * float(10 ** rng.uniform(-6, -3)),
    }[kind]
    b0 = float(10 ** rng.uniform(-1.5, 1.5))
    return al.mp.dPIEMassB0(centre=c, ell_comps=ell_from(q, ang), ra=ra, rs=rs, b0=b0), kind


# ----------------------------------------------------------------------------- exact (mpmath, K&K log form)
def exact_kk(prof, pts, dps=60):
    """The library's own analytic formula (Kassiola & Kovner ci05f: K [I*(ra) - I*(rs)], log of a complex ratio) in
    mpmath at `dps` digits, in the library's frame (centre shift + rotation by the library's angle), exact arithmetic
    on the floating-point input points. Independent of the arctan / arctanh form used by backend B."""
    import mpmath as mp
    import autogalaxy.convert as conv

    mp.mp.dps = dps
    e1, e2 = (float(v) for v in prof.ell_comps)
    eps = mp.mpf(min(max(math.hypot(e1, e2), PE.MIN_ELLIP), PE.MAX_ELLIP))
    _, ang = conv.axis_ratio_and_angle_from(ell_comps=(e1, e2), xp=np)
    th = mp.radians(mp.mpf(float(ang)))
    cs_, sn = mp.cos(th), mp.sin(th)
    ra, rs, b0 = mp.mpf(float(prof.ra)), mp.mpf(float(prof.rs)), mp.mpf(float(prof.b0))
    K = b0 * rs / (rs - ra)
    q = (1 - eps) / (1 + eps)
    sqe = mp.sqrt(eps)
    zci = mp.mpc(0, -(1 - eps * eps) / (2 * sqe))
    cy, cx = (mp.mpf(float(v)) for v in prof.centre)

    def I(x, y, c):
        rem2 = x * x / (1 + eps) ** 2 + y * y / (1 - eps) ** 2
        num = mp.mpc(q * x, 2 * sqe * mp.sqrt(c * c + rem2) - y / q)
        den = mp.mpc(x, 2 * c * sqe - y)
        return zci * mp.log(num / den)

    out = np.full((len(pts), 2), np.nan)
    for k, (py, px) in enumerate(np.asarray(pts, float)):
        dy, dx = mp.mpf(float(py)) - cy, mp.mpf(float(px)) - cx
        x = cs_ * dx + sn * dy
        y = -sn * dx + cs_ * dy
        if x == 0 and y == 0 and ra == 0:
            out[k] = 0.0  # zero-core centre: the convention of the library SIE and spherical dPIE
            continue
        z = K * (I(x, y, ra) - I(x, y, rs))
        ax, ay = z.real, z.imag
        out[k] = [float(sn * ax + cs_ * ay), float(cs_ * ax - sn * ay)]
    return out


def frame_point(prof, xprime, yprime):
    """Image-plane (y, x) of the profile-frame point (x', y') (library angle)."""
    import autogalaxy.convert as conv

    _, ang = conv.axis_ratio_and_angle_from(
        ell_comps=tuple(float(v) for v in prof.ell_comps), xp=np
    )
    th = math.radians(float(ang))
    dx = math.cos(th) * xprime - math.sin(th) * yprime
    dy = math.sin(th) * xprime + math.cos(th) * yprime
    return np.array([prof.centre[0] + dy, prof.centre[1] + dx])


# ----------------------------------------------------------------------------- 1. deflection
def test_deflection(log):
    rng = np.random.default_rng(20261130)
    res = {
        "random_far": [],
        "centre": [],
        "pstar": [],
        "large": [],
        "lenstool": None,
        "round": None,
    }
    profs = [random_edpie(rng, k) for k in ["zero", "cored", "nearcut", "tiny"] * 6]
    profs += [
        (
            al.mp.dPIEMassB0(centre=(0.3, -0.2), ell_comps=(0.0, 0.0), ra=0.2, rs=4.0, b0=1.3),
            "round_cored",
        ),
        (
            al.mp.dPIEMassB0(centre=(0.0, 0.0), ell_comps=(0.0, 0.0), ra=0.0, rs=4.0, b0=1.3),
            "round_zero",
        ),
        (
            al.mp.dPIEMassB0(
                centre=(1.0, 2.0), ell_comps=ell_from(0.2, 37.0), ra=0.5, rs=30.0, b0=10.0
            ),
            "q0.2",
        ),
        (
            al.mp.dPIEMassB0(
                centre=(1.0, 2.0), ell_comps=ell_from(0.99999, 37.0), ra=0.5, rs=30.0, b0=10.0
            ),
            "q0.99999",
        ),
    ]
    worst = {
        "B_vs_lib_far_abs": 0.0,
        "B_vs_lib_far_rel": 0.0,
        "B_vs_exact": 0.0,
        "lib_vs_exact_far": 0.0,
        "B_noise_used": 0.0,
        "B_vs_exact_near_pstar": 0.0,
        "lib_nan_points": 0,
        "B_nonfinite": 0,
        "B_vs_exact_centre": 0.0,
        "lib_vs_exact_centre": 0.0,
        "B_vs_exact_large": 0.0,
    }
    tab = PE.build_pie_tables()
    bnd = SJ.Bounds(SJ.build_tables(), mode="jax")
    for prof, kind in profs:
        pieces = PE.pieces_of(prof)
        pp = jax.tree_util.tree_map(jnp.asarray, SJ.params_from_profiles([prof], xp=np))
        nz = 0.0
        if "pie" in pp:
            nz += float(np.sum(np.asarray(bnd.pie.noise(pp["pie"]))))
        if pp["sie"]["b"].shape[0]:
            nz += float(16 * SJ.EPS * np.sum(np.asarray(bnd.sie_C(pp["sie"], {})[2])))
        scale = float(prof.ra) if float(prof.ra) > 0 else float(prof.rs)
        c = np.asarray(prof.centre, float)
        eps_, q_, _ = PE.ellip_q_phi(prof.ell_comps)
        sqe = math.sqrt(eps_)
        pst = [
            frame_point(prof, 0.0, 2 * cc * sqe)
            for cc in (float(prof.ra), float(prof.rs))
            if cc > 0
        ]
        # (a) random points at 1e-3 .. 1e2 scales, away from the p* points
        u = rng.normal(size=(400, 2))
        u /= np.hypot(*u.T)[:, None]
        r = scale * 10 ** rng.uniform(-3, 2, 400)
        P = c + r[:, None] * u
        dps = (
            np.min([np.hypot(*(P - p).T) for p in pst], axis=0) if pst else np.full(len(P), np.inf)
        )
        P = P[dps > 1e-2 * scale]
        L, Bv = lib_defl(prof, P), B_defl([prof], P)
        ex = exact_kk(prof, P[:60])
        d = np.hypot(*(L - Bv).T)
        worst["B_vs_lib_far_abs"] = max(worst["B_vs_lib_far_abs"], float(d.max()))
        worst["B_vs_lib_far_rel"] = max(
            worst["B_vs_lib_far_rel"], float((d / np.maximum(np.hypot(*L.T), 1e-300)).max())
        )
        eB = float(np.hypot(*(Bv[:60] - ex).T).max())
        eL = float(np.hypot(*(L[:60] - ex).T).max())
        worst["B_vs_exact"] = max(worst["B_vs_exact"], eB)
        worst["lib_vs_exact_far"] = max(worst["lib_vs_exact_far"], eL)
        worst["B_noise_used"] = max(worst["B_noise_used"], eB / nz)
        res["random_far"].append(
            {
                "kind": kind,
                "q": q_,
                "ra": float(prof.ra),
                "rs": float(prof.rs),
                "b0": float(prof.b0),
                "B_vs_lib": float(d.max()),
                "B_vs_exact": eB,
                "lib_vs_exact": eL,
                "noise_bound": nz,
            }
        )
        # (b) the centre: r = 0 and 1e-12 .. 1e-3 arcsec, 3 directions
        radii = np.concatenate([[0.0], 10.0 ** np.arange(-12, -2.5, 1.0)])
        rows = []
        for rr in radii:
            for a_ in (0.3, 1.9, 4.1):
                rows.append(c + rr * np.array([math.sin(a_), math.cos(a_)]))
        P = np.array(rows)
        L, Bv, ex = lib_defl(prof, P), B_defl([prof], P), exact_kk(prof, P)
        eB = np.hypot(*(Bv - ex).T)
        eL = np.hypot(*(L - ex).T)
        worst["B_nonfinite"] += int((~np.isfinite(Bv)).any(1).sum())
        worst["lib_nan_points"] += int((~np.isfinite(L)).any(1).sum())
        worst["B_vs_exact_centre"] = max(worst["B_vs_exact_centre"], float(np.nanmax(eB)))
        worst["lib_vs_exact_centre"] = max(
            worst["lib_vs_exact_centre"],
            float(np.nanmax(np.where(np.isfinite(eL), eL, np.nan)))
            if np.isfinite(eL).any()
            else 0.0,
        )
        worst["B_noise_used"] = max(worst["B_noise_used"], float(np.nanmax(eB)) / nz)
        res["centre"].append(
            {
                "kind": kind,
                "q": q_,
                "B_err_max": float(np.nanmax(eB)),
                "lib_err_max_finite": float(np.nanmax(np.where(np.isfinite(eL), eL, np.nan)))
                if np.isfinite(eL).any()
                else None,
                "lib_nan_at": [float(radii[i // 3]) for i in np.nonzero(~np.isfinite(L).all(1))[0]],
            }
        )
        # (c) the library's removable-0/0 points p*, at distances 0, 1e-14 .. 1e-2 arcsec
        for p in pst:
            rows = [
                p + dd * np.array([math.sin(a_), math.cos(a_)])
                for dd in [0.0] + [10.0**k for k in range(-14, -1, 2)]
                for a_ in (0.7, 2.6)
            ]
            P = np.array(rows)
            L, Bv, ex = lib_defl(prof, P), B_defl([prof], P), exact_kk(prof, P[2:])
            eB = float(np.hypot(*(Bv[2:] - ex).T).max())
            worst["B_vs_exact_near_pstar"] = max(worst["B_vs_exact_near_pstar"], eB)
            worst["B_noise_used"] = max(worst["B_noise_used"], eB / nz)
            worst["B_nonfinite"] += int((~np.isfinite(Bv)).any(1).sum())
            eLp = np.hypot(*(L[2:] - ex).T)
            res["pstar"].append(
                {
                    "kind": kind,
                    "q": q_,
                    "lib_at_pstar": L[0].tolist(),
                    "B_at_pstar": Bv[0].tolist(),
                    "lib_err_by_distance": [
                        [float(10.0**k), float(max(eLp[2 * j], eLp[2 * j + 1]))]
                        for j, k in enumerate(range(-14, -1, 2))
                    ],
                    "B_err_max": eB,
                }
            )
        # (d) large radius: 10 .. 1e4 profile cut radii
        u = rng.normal(size=(30, 2))
        u /= np.hypot(*u.T)[:, None]
        P = c + (float(prof.rs) * 10 ** rng.uniform(1, 4, 30))[:, None] * u
        Bv, ex = B_defl([prof], P), exact_kk(prof, P)
        eB = float(np.hypot(*(Bv - ex).T).max())
        worst["B_vs_exact_large"] = max(worst["B_vs_exact_large"], eB)
        worst["B_noise_used"] = max(worst["B_noise_used"], eB / nz)
        res["large"].append(
            {
                "kind": kind,
                "B_err": eB,
                "lib_err": float(np.hypot(*(lib_defl(prof, P) - ex).T).max()),
            }
        )
    # (e) Lenstool parameterisation: dPIEMass is dPIEMassB0 with converted parameters
    lt = al.mp.dPIEMass(
        centre=(0.5, -1.0),
        ellipticity=0.6,
        angle_pos=25.0,
        sigma=900.0,
        r_core=3.0,
        r_cut=280.0,
        redshift_object=0.39,
        redshift_source=1.5,
        cosmology=al.cosmo.FlatLambdaCDM(H0=70.0, Om0=0.3, m_nu=0.0),
    )
    P = np.array([[1.0, 2.0], [10.0, -7.0], [0.5, -1.0], [-30.0, 25.0]])
    res["lenstool"] = {
        "b0": float(lt.b0),
        "ra": float(lt.ra),
        "rs": float(lt.rs),
        "B_vs_lib": float(np.hypot(*(lib_defl(lt, P) - B_defl([lt], P)).T).max()),
        "B_vs_exact": float(np.hypot(*(B_defl([lt], P) - exact_kk(lt, P)).T).max()),
    }
    # aggregate p* behaviour of the library
    agg = {}
    for r in res["pstar"]:
        for dd, e in r["lib_err_by_distance"]:
            agg[dd] = max(agg.get(dd, 0.0), e)
    res["lib_err_near_pstar_by_distance"] = sorted(agg.items())
    res["lib_nan_at_pstar"] = sum(
        1 for r in res["pstar"] if not np.all(np.isfinite(r["lib_at_pstar"]))
    )
    res["n_pstar"] = len(res["pstar"])
    res["worst"] = worst
    log(
        f'deflection: B vs library {worst["B_vs_lib_far_abs"]:.2e}" (rel {worst["B_vs_lib_far_rel"]:.1e}) away from p*; '
        f'B vs mpmath {worst["B_vs_exact"]:.2e}" (random), {worst["B_vs_exact_centre"]:.2e}" (centre, r = 0 and 1e-12..1e-3"), '
        f'{worst["B_vs_exact_near_pstar"]:.2e}" (near p*), {worst["B_vs_exact_large"]:.2e}" (large r); B noise bound used '
        f"{worst['B_noise_used']:.3f}; B non-finite {worst['B_nonfinite']}; library NaN points {worst['lib_nan_points']} (centre) + "
        f"{res['lib_nan_at_pstar']}/{res['n_pstar']} at p*; library error near p*: "
        + ", ".join(f"{d:.0e}:{e:.1e}" for d, e in res["lib_err_near_pstar_by_distance"])
        + f"; Lenstool dPIEMass B vs lib {res['lenstool']['B_vs_lib']:.1e}"
    )
    return res


# ----------------------------------------------------------------------------- 2. tables
def test_tables(log, n=400_000, seed=11):
    """Random (q, t, position angle): exact sup over directions (720 samples + margin) of |D^2 alpha[u,u]| and
    ||D alpha|| for the unit PIE vs the table value at every node at or below t (the lookup uses the floor node)."""
    rng = np.random.default_rng(seed)
    tab = PE.build_pie_tables()
    pb = PE.PieBounds(tab, lambda q: jnp.ones_like(q))
    q = np.exp(rng.uniform(math.log(PE.Q_MIN), 0.0, n))
    q[: n // 20] = 1.0 - 10 ** rng.uniform(-6, -2, n // 20)
    t = 10 ** rng.uniform(-6, 7, n)
    t[: n // 50] = 0.0
    phi = rng.uniform(0, 2 * np.pi, n)
    pts = np.stack([t * np.sin(phi), t * np.cos(phi)], 1)
    viol_m = viol_l = 0
    rm, rl = [], []
    Hf = jax.jit(
        jax.vmap(
            jax.hessian(lambda p, qq: jnp.stack(PE.pie_frame(p[0], p[1], qq, 1.0, 1.0))),
            in_axes=(0, 0),
        )
    )
    Jf = jax.jit(
        jax.vmap(
            jax.jacfwd(lambda p, qq: jnp.stack(PE.pie_frame(p[0], p[1], qq, 1.0, 1.0))),
            in_axes=(0, 0),
        )
    )
    for i in range(0, n, 20000):
        sl = slice(i, i + 20000)
        H = np.asarray(Hf(jnp.asarray(pts[sl]), jnp.asarray(q[sl])))
        Jm = np.asarray(Jf(jnp.asarray(pts[sl]), jnp.asarray(q[sl])))
        # fine direction sup (no margin: the true value is at least the sampled max)
        a = 0.5 * (H[:, :, 0, 0] + H[:, :, 1, 1])
        b = 0.5 * (H[:, :, 0, 0] - H[:, :, 1, 1])
        cc = H[:, :, 0, 1]
        best = np.zeros(len(a))
        for ph in np.linspace(0, 2 * np.pi, 720, endpoint=False):
            v = a + b * math.cos(ph) + cc * math.sin(ph)
            best = np.maximum(best, np.hypot(v[:, 0], v[:, 1]))
        Js = 0.5 * (Jm + np.swapaxes(Jm, 1, 2))
        lt = np.abs(0.5 * (Js[:, 0, 0] + Js[:, 1, 1])) + np.hypot(
            0.5 * (Js[:, 0, 0] - Js[:, 1, 1]), Js[:, 0, 1]
        )
        iq = np.asarray(pb._iq(jnp.asarray(q[sl])))
        it = np.asarray(pb._it(jnp.asarray(t[sl])))
        mtab = pb.m_np[iq, it]
        ltab = pb.l_np[iq, it]
        viol_m += int((best > mtab).sum())
        viol_l += int((lt > ltab).sum())
        ok = best > 0
        rm += (mtab[ok] / best[ok]).tolist()
        rl += (ltab / lt).tolist()
    rm, rl = np.array(rm), np.array(rl)
    out = {
        "n": n,
        "violations_M": viol_m,
        "violations_L": viol_l,
        "M_table_over_true": {"min": float(rm.min()), "median": float(np.median(rm))},
        "L_table_over_true": {"min": float(rl.min()), "median": float(np.median(rl))},
        "q_range": [PE.Q_MIN, 1.0],
        "t_range": [0, 1e7],
        "tail_decreasing_all_q": bool(tab["pie_tail_decreasing"]),
        "build_s": float(tab["pie_build_s"]),
        "max_phi_log_ratio_M": float(tab["pie_info"][:, 1].max()),
        "max_phi_log_ratio_L": float(tab["pie_info"][:, 2].max()),
        "max_t_log_ratio": float(tab["pie_info"][:, 3].max()),
    }
    log(
        f"tables: {n} random (q, t, angle) points: violations M {viol_m}, L {viol_l}; table/true min M {rm.min():.4f} "
        f"(median {np.median(rm):.3f}), L {rl.min():.4f} (median {np.median(rl):.3f}); tail decreasing for every q: "
        f"{out['tail_decreasing_all_q']}"
    )
    return out


# ----------------------------------------------------------------------------- 3. bound property test
def bary_grid(n=24):
    pts = [(i / n, j / n) for i in range(n + 1) for j in range(n + 1 - i)]
    return np.array([(1 - a - b, a, b) for a, b in pts])


def random_triangles(rng, c, sc, n, pin=None):
    """Equilateral triangles of random orientation, side sc 10^U(-4, log10 3); 30 % contain c; 10 % (when pin is
    given) contain the point pin (e.g. the library's p* point); the rest at gap sc 10^U(-4, log10 30)."""
    s = sc * 10 ** rng.uniform(-4, math.log10(3), n)
    R = s / math.sqrt(3)
    th = rng.uniform(0, 2 * np.pi, n)
    u = rng.uniform(size=n)
    contain = u < 0.3
    on_pin = (u >= 0.3) & (u < 0.4) if pin is not None else np.zeros(n, bool)
    gap = sc * 10 ** rng.uniform(-4, math.log10(30), n)
    phi = rng.uniform(0, 2 * np.pi, n)
    dist = np.where(contain | on_pin, 0.0, R + gap)
    g = c + dist[:, None] * np.stack([np.sin(phi), np.cos(phi)], 1)
    V = g[:, None, :] + R[:, None, None] * np.stack(
        [
            np.stack([np.sin(th + k * 2 * np.pi / 3), np.cos(th + k * 2 * np.pi / 3)], 1)
            for k in range(3)
        ],
        1,
    )
    for mask, target in ((contain, c), (on_pin, pin)):
        if mask.any():
            lam = rng.dirichlet([1, 1, 1], mask.sum())
            inside = np.einsum("nk,nkd->nd", lam, V[mask])
            V[mask] += (np.asarray(target) - inside)[:, None, :]
    return V, s, contain | on_pin


def test_property(log, n_tri=500, n_models=40, seed=20261130):
    """Per random elliptical dPIE (zero-core, cored, near-cut, tiny core; q 0.2-0.999): random triangles at the scales of
    each core and of the cut (half each), 30 % containing the centre (and 10 % the library's p* point). True error = max
    over 325 barycentric points of |alpha_B(x) - sum lambda_i alpha_B(v_i)|. Bound = sum over the profile's pieces of
    eps_piece (Bounds.eps_parts, no noise). Violation: true > eps (1 + 1e-9) + 1e-13 b0 rs/(rs - ra)."""
    rng = np.random.default_rng(seed)
    lam = bary_grid()
    bnd = SJ.Bounds(SJ.build_tables(), mode="jax")
    res = {}
    for m in range(n_models):
        kind = ["zero", "cored", "nearcut", "tiny"][m % 4]
        prof, _ = random_edpie(rng, kind)
        c = np.asarray(prof.centre, float)
        eps_, q_, _ = PE.ellip_q_phi(prof.ell_comps)
        par = jax.tree_util.tree_map(jnp.asarray, SJ.params_from_profiles([prof], xp=np))
        ra, rs, b0 = float(prof.ra), float(prof.rs), float(prof.b0)
        K = b0 * rs / (rs - ra) if ra > 0 else b0
        for sc_name, sc in (("core", ra if ra > 0 else 0.01 * rs), ("cut", rs)):
            pin = frame_point(prof, 0.0, 2 * (ra if ra > 0 else rs) * math.sqrt(eps_))
            V, s, contain = random_triangles(rng, c, sc, n_tri, pin=pin)
            pts = np.einsum("pk,nkd->npd", lam, V)
            A = np.asarray(SJ.defl_B(par, jnp.asarray(pts.reshape(-1, 2)))).reshape(pts.shape)
            Av = np.asarray(SJ.defl_B(par, jnp.asarray(V.reshape(-1, 2)))).reshape(V.shape)
            interp = np.einsum("pk,nkd->npd", lam, Av)
            err = np.hypot(*(A - interp).transpose(2, 0, 1))
            true = np.max(err, axis=1)
            g = V.mean(1)
            tot, nzp = bnd.eps_parts(par, {}, jnp.asarray(g), jnp.asarray(V), jnp.asarray(s))
            eps_b = np.asarray(tot)  # interpolation bound alone
            eps_j = eps_b + np.asarray(
                nzp
            )  # + the implementation-noise terms the solver adds (incl. input rounding)
            tol = 1e-13 * K
            viol = true > eps_j * (
                1 + 1e-9
            )  # the solver's criterion: bound + noise (no extra tolerance)
            viol_b = true > eps_b * (1 + 1e-9) + tol  # the earlier criterion: bound alone + 1e-13 K
            tight = eps_j / np.maximum(true, 1e-300)
            key = f"{kind}"
            r = res.setdefault(
                key,
                {
                    "profiles": 0,
                    "triangles": 0,
                    "containing": 0,
                    "violations": 0,
                    "violations_bound_only": 0,
                    "nonfinite_true": 0,
                    "tight": [],
                    "worst": None,
                    "q": [],
                },
            )
            r["profiles"] += 1 if sc_name == "core" else 0
            r["q"].append(q_)
            r["triangles"] += n_tri
            r["containing"] += int(contain.sum())
            r["violations"] += int(viol.sum())
            r["violations_bound_only"] += int(viol_b.sum())
            r["nonfinite_true"] += int((~np.isfinite(true)).sum())
            ok = np.isfinite(tight) & (true > 10 * tol)
            r["tight"] += tight[ok].tolist()
            if viol.any():
                k = int(np.argmax(true / np.maximum(eps_j, 1e-300)))
                r["worst"] = {
                    "true": float(true[k]),
                    "eps": float(eps_j[k]),
                    "s": float(s[k]),
                    "contain": bool(contain[k]),
                    "q": q_,
                    "ra": ra,
                    "rs": rs,
                    "b0": b0,
                }
    out = {}
    for k, r in res.items():
        ti = np.array(r.pop("tight"))
        qq = r.pop("q")
        r["q_range"] = [float(min(qq)), float(max(qq))]
        r["tightness_bound_over_true"] = {
            "median": float(np.median(ti)),
            "min": float(ti.min()),
            "p10": float(np.percentile(ti, 10)),
        }
        out[k] = r
        log(
            f"property {k:<8} profiles {r['profiles']} triangles {r['triangles']} (containing centre or p* {r['containing']}): "
            f"violations (bound + noise) {r['violations']}, (bound alone + 1e-13 K) {r['violations_bound_only']}; non-finite {r['nonfinite_true']}; bound/true median {r['tightness_bound_over_true']['median']:.3g} "
            f"min {r['tightness_bound_over_true']['min']:.3g}; q {r['q_range'][0]:.2f}-{r['q_range'][1]:.3f}"
        )
    return out


# ----------------------------------------------------------------------------- 4. identity on existing families
def test_identity(log):
    """The hooks must not change anything for models without an elliptical dPIE: the params pytree has no 'pie' key,
    defl_B and eps_parts are bit-identical to the same calls with the pie hooks bypassed (checked by structure)."""
    import test_bounds_jax as tb

    rng = np.random.default_rng(5)
    profs = [p for _, p in tb.random_profiles(rng)]
    par = SJ.params_from_profiles(profs, xp=np)
    keys = sorted(par.keys())
    st = SJ.structure_of(profs)
    out = {
        "param_keys": keys,
        "no_pie_key": "pie" not in par,
        "counts": st["counts"],
        "refuse": st["refuse"],
    }
    log(
        f"identity: existing families -> params keys {keys}, counts {st['counts']} (no 'pie' entry: {out['no_pie_key']})"
    )
    return out


# ----------------------------------------------------------------------------- 5. member-centre (cut) test and proven-faint class
def ell_model(rng, kind):
    """Random lens with zero-core ELLIPTICAL dPIEs (each stacked as an SIE piece + a smooth PIE piece).
    cluster: cored elliptical dPIE host (q U(0.3, 0.9), ra U(1, 5)", rs 150", b0 U(8, 25)") + shear U(-0.1, 0.1),
             members within 25": 2 zero-core elliptical dPIEs (b0 U(0.02, 1)", rs max(5, 10 b0)", q U(0.3, 1)),
             1 zero-core spherical dPIE, 1 cored elliptical dPIE (ra 0.3 b0; regular, part of the rest).
    galaxy:  zero-core elliptical dPIE (b0 U(0.5, 3)", rs U(5, 50)", q U(0.2, 0.98)) + shear U(-0.2, 0.2) and, with
             probability 1/2, an SIS subhalo b U(0.005, 0.1)" within 2"."""
    if kind == "galaxy":
        q = float(rng.uniform(0.2, 0.98))
        profs = [
            al.mp.dPIEMassB0(
                centre=tuple(rng.uniform(-0.3, 0.3, 2)),
                ell_comps=ell_from(q, rng.uniform(0, 180)),
                ra=0.0,
                rs=float(rng.uniform(5, 50)),
                b0=float(rng.uniform(0.5, 3)),
            ),
            al.mp.ExternalShear(
                gamma_1=float(rng.uniform(-0.2, 0.2)), gamma_2=float(rng.uniform(-0.2, 0.2))
            ),
        ]
        if rng.uniform() < 0.5:
            r = 2 * math.sqrt(rng.uniform())
            t = rng.uniform(0, 2 * np.pi)
            profs.append(
                al.mp.IsothermalSph(
                    centre=(r * math.sin(t), r * math.cos(t)),
                    einstein_radius=float(rng.uniform(0.005, 0.1)),
                )
            )
        return profs
    pos = lambda: tuple(
        25
        * math.sqrt(rng.uniform())
        * np.array([math.sin(t := rng.uniform(0, 2 * np.pi)), math.cos(t)])
    )
    profs = [
        al.mp.dPIEMassB0(
            centre=tuple(rng.normal(0, 0.5, 2)),
            ell_comps=ell_from(float(rng.uniform(0.3, 0.9)), rng.uniform(0, 180)),
            ra=float(rng.uniform(1, 5)),
            rs=150.0,
            b0=float(rng.uniform(8, 25)),
        ),
        al.mp.ExternalShear(
            gamma_1=float(rng.uniform(-0.1, 0.1)), gamma_2=float(rng.uniform(-0.1, 0.1))
        ),
    ]
    for _ in range(2):
        b0 = float(rng.uniform(0.02, 1))
        profs.append(
            al.mp.dPIEMassB0(
                centre=pos(),
                ell_comps=ell_from(float(rng.uniform(0.3, 1.0)), rng.uniform(0, 180)),
                ra=0.0,
                rs=max(5.0, 10 * b0),
                b0=b0,
            )
        )
    b0 = float(rng.uniform(0.02, 1))
    profs.append(al.mp.dPIEMassB0Sph(centre=pos(), ra=0.0, rs=max(5.0, 10 * b0), b0=b0))
    b0 = float(rng.uniform(0.05, 1))
    profs.append(
        al.mp.dPIEMassB0(
            centre=pos(),
            ell_comps=ell_from(float(rng.uniform(0.3, 0.9)), rng.uniform(0, 180)),
            ra=0.3 * b0,
            rs=max(5.0, 10 * b0),
            b0=b0,
        )
    )
    return profs


def zero_core_centres(profs):
    out = []
    for p in profs:
        n = type(p).__name__
        if n in ("IsothermalSph", "Isothermal"):
            out.append((np.asarray(p.centre, float), float(p.einstein_radius), n))
        elif n in ("dPIEMassB0Sph", "dPIEMassSph", "dPIEMassB0", "dPIEMass") and float(p.ra) == 0.0:
            out.append((np.asarray(p.centre, float), float(p.b0), n))
    return out


def test_cut_faint(log, n_models=60, n_cells=400, mus=(0.1, 0.3, 1.0), seed=20261201):
    """Member-centre (cut) test, shipped path (radial pre-test OR hierarchical SIE test, sie_refine 4) and the 720-sample
    path, and the proven-faint class, on lenses with zero-core elliptical dPIEs. Same protocol as test_cut_jax.py
    (planted roots: an exclusion is a VIOLATION; dense search: a root found in an excluded cell is a VIOLATION) and
    test_faint_jax.py (|det A| at 231 barycentric points + vertices + 40 near-centre points of every faint cell; a point
    with |det A| <= 1 / mu_min is a VIOLATION; mu_min = 0 must classify nothing). Backend B equals the exact model to
    round-off (test 'deflection'), so implemented- and exact-model roots coincide."""
    import test_cut_jax as TC
    import test_faint_jax as TF
    from jax import lax
    from solver_proto import inside_mask

    rng = np.random.default_rng(seed)
    bnd = SJ.Bounds(SJ.build_tables(), mode="jax")
    lam40 = np.array(
        [(1 - i / 40 - j / 40, i / 40, j / 40) for i in range(41) for j in range(41 - i)]
    )
    lam20 = np.array(
        [(1 - i / 20 - j / 20, i / 20, j / 20) for i in range(21) for j in range(21 - i)]
    )

    @jax.jit
    def run_cut(params, V, beta, ratio):
        sing = SJ.singular_setup(params, bnd, {})
        g = V.mean(1)
        sel = SJ.sing_select(sing, g)
        s = jnp.sqrt(((V[:, 0] - V[:, 1]) ** 2).sum(-1))
        T = V - ratio * SJ.defl_B(params, V.reshape(-1, 2)).reshape(V.shape)
        tot, nz, tr, nr = bnd.eps_parts(params, {}, g, V, s, excl=sel["excl"])
        dfp = bnd.delta_fp(params, {}, 62.0, ratio, 12)

        def one(Vi, Ti, gi, si, b, tri, nri, sl, **kw):
            return SJ.cut_exclude(
                params,
                sing,
                jax.tree_util.tree_map(lambda q: q[None], sl),
                Vi[None],
                Ti[None],
                gi[None],
                si,
                b,
                ratio,
                dfp,
                tri[None],
                nri[None],
                **kw,
            )[0]

        args = (V, T, g, s, beta, tr, nr, sel)
        full = jax.vmap(one)(*args)
        shipped = jax.vmap(lambda *z: one(*z, skip_sie=True))(*args) | jax.vmap(
            lambda *z: one(*z, sie_refine=4)
        )(*args)
        return full, shipped, sel["code"]

    @jax.jit
    def beta_of(params, X, ratio):
        return X - ratio * SJ.defl_B(params, X)

    def F(params, x, b, ratio):
        return x - ratio * SJ.defl_B(params, x[None])[0] - b

    @jax.jit
    def newton_many(params, x0, b, ratio, cell_s):
        def one(x, bb):
            def body(_, x):
                J = jax.jacfwd(F, argnums=1)(params, x, bb, ratio)
                dx = -jnp.linalg.solve(J, F(params, x, bb, ratio))
                L = jnp.sqrt((dx * dx).sum())
                xn = x + dx * jnp.minimum(1.0, cell_s / jnp.maximum(L, 1e-300))
                return jnp.where(jnp.all(jnp.isfinite(xn)), xn, x)

            x = lax.fori_loop(0, 25, body, x)
            J = jax.jacfwd(F, argnums=1)(params, x, bb, ratio)
            r = F(params, x, bb, ratio)
            return x, jnp.sqrt((r * r).sum()), 1.0 / jnp.linalg.det(J)

        return jax.vmap(one)(x0, b)

    @jax.jit
    def classify(params, V, ratio, mu):
        sing = SJ.singular_setup(params, bnd, {})
        f, parts = SJ.faint_cells(params, bnd, sing, V, ratio, mu, return_parts=True)
        return f, parts["code"], parts["rho"]

    @jax.jit
    def absdet(params, X, ratio):
        def one(x):
            J = jax.jacfwd(lambda z: z - ratio * SJ.defl_B(params, z[None])[0])(x)
            return jnp.abs(J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0])

        return jax.vmap(one)(X)

    cut = {
        "planted": {"cells": 0, "excl_full": 0, "excl_shipped": 0, "violations": 0, "examples": []},
        "dense": {
            "cells": 0,
            "excl_full": 0,
            "excl_shipped": 0,
            "roots_in_excluded": 0,
            "roots_in_excluded_mu_gt_0.1": 0,
            "examples": [],
        },
        "cells_by_code": {"sis": 0, "sie": 0, "dpie0": 0},
        "excluded_by_code": {"sis": 0, "sie": 0, "dpie0": 0},
        "shipped_not_full": 0,
        "full_not_shipped": 0,
    }
    faint = {
        f"{m:g}": {
            "cells": 0,
            "faint": 0,
            "points": 0,
            "violations": 0,
            "min_ratio": None,
            "faint_sie_pieces": 0,
        }
        for m in mus
    }
    faint0 = {"cells": 0, "faint": 0}
    t0 = time.time()
    for mi in range(n_models):
        kind = "cluster" if mi % 2 == 0 else "galaxy"
        profs = ell_model(rng, kind)
        params = jax.tree_util.tree_map(jnp.asarray, SJ.params_from_profiles(profs, xp=np))
        ratio = float(rng.uniform(0.5, 1.0))
        zc = zero_core_centres(profs)
        for test in ("planted", "dense"):
            k = rng.integers(0, len(zc), n_cells)
            Vs = []
            for j in range(len(zc)):
                nj = int((k == j).sum())
                if nj:
                    Vs.append(TC.cells_around(rng, zc[j][0], nj)[0])
            V = np.concatenate(Vs)
            n = len(V)
            x = np.einsum("nk,nkd->nd", rng.dirichlet([1, 1, 1], n), V)
            if test == "planted":
                near = rng.uniform(size=n) < 1 / 3
                cnear = np.array(
                    [zc[int(np.argmin([np.hypot(*(v.mean(0) - z[0])) for z in zc]))][0] for v in V]
                )
                rr = 10 ** rng.uniform(-7, -2, n)
                tt = rng.uniform(0, 2 * np.pi, n)
                xn = cnear + rr[:, None] * np.stack([np.sin(tt), np.cos(tt)], 1)
                ok = np.array([inside_mask(V[i : i + 1], xn[i])[0] for i in range(n)])
                x = np.where((near & ok)[:, None], xn, x)
                beta = np.asarray(beta_of(params, jnp.asarray(x), ratio))
            else:
                off = 10 ** rng.uniform(-6, -1, n)
                tt = rng.uniform(0, 2 * np.pi, n)
                beta = np.asarray(beta_of(params, jnp.asarray(x), ratio)) + off[:, None] * np.stack(
                    [np.sin(tt), np.cos(tt)], 1
                )
            fin = np.all(np.isfinite(beta), 1)
            V, beta, x = V[fin], beta[fin], x[fin]
            full, shipped, code = [
                np.asarray(v) for v in run_cut(params, jnp.asarray(V), jnp.asarray(beta), ratio)
            ]
            ex = full | shipped
            names = np.array(["sis", "sie", "dpie0"])[code]
            for nm in ("sis", "sie", "dpie0"):
                cut["cells_by_code"][nm] += int((names == nm).sum())
                cut["excluded_by_code"][nm] += int((ex & (names == nm)).sum())
            cut["shipped_not_full"] += int((shipped & ~full).sum())
            cut["full_not_shipped"] += int((full & ~shipped).sum())
            st = cut[test]
            st["cells"] += len(V)
            st["excl_full"] += int(full.sum())
            st["excl_shipped"] += int(shipped.sum())
            if test == "planted":
                st["violations"] += int(ex.sum())
                for i in np.nonzero(ex)[0][:5]:
                    st["examples"].append(
                        {"model": mi, "cell": V[i].tolist(), "x": x[i].tolist(), "code": names[i]}
                    )
            else:
                for i in np.nonzero(ex)[0]:
                    P = lam40 @ V[i]
                    res = np.hypot(
                        *(np.asarray(beta_of(params, jnp.asarray(P), ratio)) - beta[i]).T
                    )
                    best = np.argsort(np.where(np.isfinite(res), res, np.inf))[:12]
                    s_i = float(np.hypot(*(V[i, 0] - V[i, 1])))
                    xr, rr_, mu = [
                        np.asarray(v)
                        for v in newton_many(
                            params,
                            jnp.asarray(P[best]),
                            jnp.asarray(np.repeat(beta[i][None], len(best), 0)),
                            ratio,
                            s_i,
                        )
                    ]
                    hit = [
                        j
                        for j in range(len(best))
                        if rr_[j] < 1e-9 and inside_mask(V[i : i + 1], xr[j])[0]
                    ]
                    if hit:
                        st["roots_in_excluded"] += 1
                        st["roots_in_excluded_mu_gt_0.1"] += int(any(abs(mu[j]) > 0.1 for j in hit))
                        if len(st["examples"]) < 10:
                            st["examples"].append(
                                {
                                    "model": mi,
                                    "cell": V[i].tolist(),
                                    "beta": beta[i].tolist(),
                                    "code": names[i],
                                    "roots": [xr[j].tolist() for j in hit],
                                }
                            )
        # proven-faint
        k = rng.integers(0, len(zc), n_cells)
        Vs, cont, cen = [], [], []
        for j in range(len(zc)):
            nj = int((k == j).sum())
            if nj:
                V, s, c_ = TF.cells(rng, zc[j][0], zc[j][1], nj)
                Vs.append(V)
                cont.append(c_)
                cen.append(np.repeat(zc[j][0][None], nj, 0))
        V, cont, cen = np.concatenate(Vs), np.concatenate(cont), np.concatenate(cen)
        f0 = np.asarray(classify(params, jnp.asarray(V), ratio, 0.0)[0])
        faint0["cells"] += len(V)
        faint0["faint"] += int(f0.sum())
        for m in mus:
            S = faint[f"{m:g}"]
            f, code, rho = [np.asarray(v) for v in classify(params, jnp.asarray(V), ratio, m)]
            S["cells"] += len(V)
            S["faint"] += int(f.sum())
            S["faint_sie_pieces"] += int((f & (code == 1)).sum())
            idx = np.nonzero(f)[0]
            if not len(idx):
                continue
            pts = []
            for i in idx:
                P = [lam20 @ V[i], V[i]]
                if cont[i]:
                    rr = 10 ** rng.uniform(-7, math.log10(max(rho[i], 2e-7)), 40)
                    tt = rng.uniform(0, 2 * np.pi, 40)
                    Q = cen[i] + rr[:, None] * np.stack([np.sin(tt), np.cos(tt)], 1)
                    P.append(Q[np.array([inside_mask(V[i : i + 1], q_)[0] for q_ in Q])])
                pts.append(np.concatenate(P))
            pts = np.concatenate(pts)
            d = np.asarray(absdet(params, jnp.asarray(pts), ratio))
            ok = np.isfinite(d)
            S["points"] += int(ok.sum())
            S["violations"] += int((ok & (d <= 1.0 / m)).sum())
            mr = float(np.min(d[ok]) * m) if ok.any() else None
            S["min_ratio"] = mr if S["min_ratio"] is None else min(S["min_ratio"], mr)
        if (mi + 1) % 10 == 0:
            print(
                f"model {mi + 1}: cut planted {cut['planted']['excl_shipped']}/{cut['planted']['cells']} excluded, violations "
                f"{cut['planted']['violations']}; dense roots in excluded {cut['dense']['roots_in_excluded']}; faint "
                + ", ".join(
                    f"{k_}: {v['faint']}/{v['cells']} viol {v['violations']}"
                    for k_, v in faint.items()
                )
                + f" ({time.time() - t0:.0f}s)",
                flush=True,
            )
    out = {
        "cut": cut,
        "faint": faint,
        "faint_mu0": faint0,
        "models": n_models,
        "cells_per_model": n_cells,
    }
    log(
        f"cut test (elliptical zero-core as SIE piece): planted roots {cut['planted']['cells']} cells, excluded "
        f"{cut['planted']['excl_shipped']} (shipped) / {cut['planted']['excl_full']} (720-sample) -> VIOLATIONS {cut['planted']['violations']}; "
        f"dense {cut['dense']['cells']} cells, excluded {cut['dense']['excl_shipped']}/{cut['dense']['excl_full']}, roots in excluded "
        f"{cut['dense']['roots_in_excluded']} (|mu|>0.1: {cut['dense']['roots_in_excluded_mu_gt_0.1']}); cells by code {cut['cells_by_code']}, "
        f"excluded {cut['excluded_by_code']}; shipped-only {cut['shipped_not_full']}, full-only {cut['full_not_shipped']}"
    )
    log(
        "faint: "
        + "; ".join(
            f"mu_min {k_}: {v['faint']}/{v['cells']} faint ({v['faint_sie_pieces']} at SIE pieces), "
            f"{v['points']} points, VIOLATIONS {v['violations']}, min |detA|/(1/mu) {v['min_ratio']}"
            for k_, v in faint.items()
        )
        + f"; mu_min 0: {faint0['faint']}/{faint0['cells']}"
    )
    return out


# ----------------------------------------------------------------------------- 6. NFWMCRLudlowSph adapter
def test_nfwmcr(log):
    """NFWMCRLudlowSph (mass_at_200, redshifts, cosmology) -> the solver's spherical-NFW parameters (kappa_s,
    scale_radius read from the library object, which ran the cosmology / Ludlow c(M) itself). Checks: the class is
    accepted (structure_of), the stacked parameters equal the object's attributes bit for bit, and backend B equals the
    library deflection at r = 0, 1e-12 .. 1e-3" and 1e-3 .. 1e3 scale radii."""
    import bounds as B

    rng = np.random.default_rng(3)
    rows = []
    worst_far = worst_near = 0.0
    for m200 in (1e9, 1e11, 1e13, 1e14, 1e15):
        for zl, zs in ((0.3, 1.0), (0.5, 2.0), (0.39, 3.0)):
            p = al.mp.NFWMCRLudlowSph(
                centre=tuple(rng.uniform(-2, 2, 2)),
                mass_at_200=m200,
                redshift_object=zl,
                redshift_source=zs,
            )
            st = SJ.structure_of([p])
            par = SJ.params_from_profiles([p], xp=np)
            same = bool(par["nfw"]["ks"][0] == p.kappa_s and par["nfw"]["rs"][0] == p.scale_radius)
            c = np.asarray(p.centre, float)
            rs = float(p.scale_radius)
            u = rng.normal(size=(80, 2))
            u /= np.hypot(*u.T)[:, None]
            P_far = c + (rs * 10 ** rng.uniform(-3, 3, 80))[:, None] * u
            rad = np.concatenate([[0.0], 10.0 ** np.arange(-12, -2.5, 1.0)])
            P_near = c + rad[:, None] * np.array([[math.sin(0.4), math.cos(0.4)]])
            dfar = np.hypot(*(lib_defl(p, P_far) - B_defl([p], P_far)).T)
            amp = float(p.kappa_s) * rs
            dnear = np.hypot(*(lib_defl(p, P_near) - B_defl([p], P_near)).T)
            worst_far = max(
                worst_far, float((dfar / np.maximum(np.hypot(*lib_defl(p, P_far).T), 1e-300)).max())
            )
            worst_near = max(worst_near, float(dnear.max()))
            pb = B.bound_for_profile(p)
            rows.append(
                {
                    "mass_at_200": m200,
                    "z_l": zl,
                    "z_s": zs,
                    "kappa_s": float(p.kappa_s),
                    "scale_radius": rs,
                    "accepted": not st["refuse"],
                    "family": SJ.FAMILY_OF.get("NFWMCRLudlowSph"),
                    "params_bit_equal": same,
                    "B_vs_lib_rel_far": float(
                        (dfar / np.maximum(np.hypot(*lib_defl(p, P_far).T), 1e-300)).max()
                    ),
                    "B_vs_lib_abs_near": float(dnear.max()),
                    "amp": amp,
                    "numpy_bound_status": pb.status,
                }
            )
    out = {
        "rows": rows,
        "worst_rel_far": worst_far,
        "worst_abs_near": worst_near,
        "all_accepted": all(r["accepted"] for r in rows),
        "all_bit_equal": all(r["params_bit_equal"] for r in rows),
    }
    log(
        f"NFWMCRLudlowSph: {len(rows)} (mass, z) combinations, accepted {out['all_accepted']}, stacked params == object's "
        f"kappa_s / scale_radius bit for bit {out['all_bit_equal']}; backend B vs library: rel {worst_far:.1e} at 1e-3..1e3 r_s, "
        f'abs {worst_near:.1e}" at r = 0 and 1e-12..1e-3"; NumPy bounds status {rows[0]["numpy_bound_status"]}'
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "test", choices=["deflection", "tables", "property", "identity", "cutfaint", "nfwmcr"]
    )
    ap.add_argument("--n", type=int, default=400_000)
    ap.add_argument("--n-tri", type=int, default=500)
    ap.add_argument("--models", type=int, default=40)
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    lines = []

    def log(m):
        print(m, flush=True)
        lines.append(m)

    t0 = time.time()
    if a.test == "deflection":
        out = test_deflection(log)
    elif a.test == "tables":
        out = test_tables(log, n=a.n)
    elif a.test == "property":
        out = test_property(log, n_tri=a.n_tri, n_models=a.models)
    elif a.test == "nfwmcr":
        out = test_nfwmcr(log)
    elif a.test == "cutfaint":
        out = test_cut_faint(log, n_models=a.models, n_cells=a.n_tri)
    else:
        out = test_identity(log)
    out["wall_s"] = time.time() - t0
    (cs.RESULTS / f"elliptical_{a.test}{a.suffix}.json").write_text(
        json.dumps(out, indent=1, default=float)
    )
    progress(f"test_elliptical {a.test}{a.suffix}: " + " | ".join(lines)[:1500])


if __name__ == "__main__":
    main()
