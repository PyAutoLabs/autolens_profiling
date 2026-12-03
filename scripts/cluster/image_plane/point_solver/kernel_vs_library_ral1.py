"""ral1 (2026-12-02): the library's elliptical dPIE and elliptical NFW deflections at PyAutoGalaxy 67fcc7fc against this
project's kernels (the solver's own deflection, solver_certified_jax.defl_B: pie_elliptical pieces + SIE for the dPIE,
nfw_elliptical_jac.nfw_defl_j for the NFW) and, for the NFW, against the 50-60 digit references of review 2
(scripts/review2/r2_ref.py: HK24 closed form at dps 60, Keeton integrals at the foci, 6th-order central differences
for the Jacobian and Hessian).

Compared, per profile and per point category:
  values     library NumPy (deflections_yx_2d_from, xp=np) and library JAX (xp=jnp, jit) vs project
  jacobian   jax.jacfwd of the library JAX deflection vs jax.jacfwd of the project's; the library's analytic Hessian of
             the potential where it has one (dPIE: analytical_hessian_2d_from; NFW: convergence_2d_from + shear_yx_2d_from,
             J = [[k - g1, g2], [g2, k + g1]] in (y, x)) vs the project's jacfwd
  second     jax.jacfwd(jax.jacfwd(.)) of both (the library NFW carries a custom_jvp; second order through it)
  mp         unit NFW profiles (kappa_s = r_s = 1, centre 0, angle 0) only: values / Jacobian / second derivatives vs
             r2_ref at a subset of points
Points (profile frame, units of the scale radius r_s; dPIE: of the cut radius rs, plus a set round the core ra):
dense log-uniform 1e-3 .. 1e2 with uniform angle; the centre and 1e-12 .. 1e-3 from it; the foci exactly and 1e-12 ..
1e-3 r_s from them (NFW); the minor and major axes; xi = 1 +- 1e-12 .. 1e-2 (NFW); q -> 1 profiles.
Differences in arcsec (Jacobian: dimensionless; second derivatives: 1/arcsec); relative = |d| / |reference| (norms).

usage: python kernel_vs_library_ral1.py [--n 20000] [--mp 1]      -> results/ral1/kernel_vs_library.json
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "review2"))

import autogalaxy as ag  # noqa: E402

import solver_certified_jax as SJ  # noqa: E402
import nfw_elliptical as NE  # noqa: E402
import pie_elliptical as PE  # noqa: E402

OUT = (
    Path(os.environ.get("PSR_RAL1_OUT", str(__import__("_paths").RESULTS / "ral1")))
    / "kernel_vs_library.json"
)


def to_sky(F, c, phi_deg, scale):
    """frame points (x', y') in units of scale -> sky (y, x)."""
    ph = math.radians(phi_deg)
    cs, sn = math.cos(ph), math.sin(ph)
    xr, yr = F[:, 0] * scale, F[:, 1] * scale
    dx = cs * xr - sn * yr
    dy = sn * xr + cs * yr
    return np.stack([c[0] + dy, c[1] + dx], 1)


def _dirs(rng, n):
    t = rng.uniform(0, 2 * np.pi, n)
    return np.stack([np.cos(t), np.sin(t)], 1)


def categories(rng, kind, q, n, ra_over_rs=None):
    e = math.sqrt(max((1 - q) * (1 + q), 0.0))
    cat = {}
    r = 10 ** rng.uniform(-3, 2, n)
    cat["dense_1e-3_1e2"] = r[:, None] * _dirs(rng, n)
    cat["centre"] = np.concatenate(
        [np.zeros((1, 2)), (10 ** rng.uniform(-12, -3, 300))[:, None] * _dirs(rng, 300)]
    )
    m = 300
    cat["minor_axis"] = np.stack(
        [np.zeros(m), np.concatenate([10 ** rng.uniform(-6, 2, m - 2), [-1.0, 1.0]])], 1
    )
    cat["major_axis"] = np.stack(
        [np.concatenate([10 ** rng.uniform(-6, 2, m - 2), [-0.5, 0.5]]), np.zeros(m)], 1
    )
    if kind == "nfw" and e > 0:
        f = np.array([[e, 0.0], [-e, 0.0]])
        near = (10 ** rng.uniform(-12, -3, 400))[:, None] * _dirs(rng, 400)
        cat["focus_exact"] = f
        cat["focus_1e-12_1e-3"] = f[rng.integers(2, size=400)] + near
        # xi = 1 +- d: xi^2 = x^2 + y^2 / q^2
        d = 10 ** rng.uniform(-12, -2, 300) * rng.choice([-1, 1], 300)
        t = rng.uniform(0, 2 * np.pi, 300)
        xi = 1 + d
        cat["xi_near_1"] = np.stack([xi * np.cos(t), q * xi * np.sin(t)], 1)
    if kind == "dpie" and ra_over_rs:
        rc = ra_over_rs * 10 ** rng.uniform(-3, 1, 2000)
        cat["core_1e-3_10ra"] = rc[:, None] * _dirs(rng, 2000)
    return cat


def stats(a, b, F, scale):
    """a, b (N, ...) -> max abs / rel diff (norms over the trailing axes), where, NaN counts."""
    a = np.asarray(a, float).reshape(len(F), -1)
    b = np.asarray(b, float).reshape(len(F), -1)
    na, nb = ~np.isfinite(a).all(1), ~np.isfinite(b).all(1)
    ok = ~(na | nb)
    out = {"n": int(len(F)), "nan_or_inf_lib": int(na.sum()), "nan_or_inf_ref": int(nb.sum())}
    if na.any():
        out["nan_lib_where_r"] = [float(v) for v in np.hypot(*F[na].T)[:5]]
    if ok.any():
        d = np.linalg.norm(a[ok] - b[ok], axis=1)
        nr = np.linalg.norm(b[ok], axis=1)
        rel = d / np.maximum(nr, 1e-300)
        i, j = int(np.argmax(d)), int(np.argmax(np.where(nr > 0, rel, 0)))
        Fo = F[ok]
        out.update(
            max_abs=float(d[i]),
            at_abs=[float(v) for v in Fo[i]],
            ref_norm_at_abs=float(nr[i]),
            max_rel=float(rel[j]) if (nr > 0).any() else None,
            at_rel=[float(v) for v in Fo[j]],
            median_abs=float(np.median(d)),
            frame_units_of_scale=scale,
        )
    return out


def library_fns(prof):
    f_np = lambda X: np.asarray(prof.deflections_yx_2d_from(grid=ag.Grid2DIrregular(X), xp=np))
    f_j = jax.jit(lambda X: prof.deflections_yx_2d_from(grid=ag.Grid2DIrregular(X), xp=jnp).array)
    one = lambda x: prof.deflections_yx_2d_from(grid=ag.Grid2DIrregular(x[None]), xp=jnp).array[0]
    J = jax.jit(jax.vmap(jax.jacfwd(one)))
    H = jax.jit(jax.vmap(jax.jacfwd(jax.jacfwd(one))))
    return f_np, f_j, J, H


def project_fns(prof):
    P = jax.tree_util.tree_map(jnp.asarray, SJ.params_from_profiles([prof], xp=np))
    f = jax.jit(lambda X: SJ.defl_B(P, X))
    one = lambda x: SJ.defl_B(P, x[None])[0]
    return f, jax.jit(jax.vmap(jax.jacfwd(one))), jax.jit(jax.vmap(jax.jacfwd(jax.jacfwd(one))))


def lib_analytic_jac(prof, X, kind, phi=0.0):
    g = ag.Grid2DIrregular(X)
    if kind == "dpie":
        # @transform without rotate_back: the components are in the profile frame; rotate to the sky, (y, x) order
        hyy, hxy, hyx, hxx = (np.asarray(v) for v in prof.analytical_hessian_2d_from(grid=g, xp=np))
        Jf = np.stack([np.stack([hyy, hyx], -1), np.stack([hxy, hxx], -1)], -2)
        c, s = math.cos(math.radians(phi)), math.sin(math.radians(phi))
        Rv = np.array([[c, -s], [s, c]])  # (y, x) sky -> (y', x') frame
        return np.einsum("ji,njk,kl->nil", Rv, Jf, Rv)
    k = np.asarray(prof.convergence_2d_from(grid=g, xp=np)).ravel()
    sh = np.asarray(prof.shear_yx_2d_from(grid=g, xp=np))
    g2, g1 = sh[:, 0], sh[:, 1]
    return np.stack([np.stack([k - g1, g2], -1), np.stack([g2, k + g1], -1)], -2)


def chunks(f, X, n=4000):
    """f over X in fixed-size chunks (the last one padded with copies of X[0]): one compile per function."""
    n = min(n, 512) if len(X) <= 512 else n
    out = []
    for i in range(0, len(X), n):
        x = X[i : i + n]
        k = len(x)
        if k < n:
            x = np.concatenate([x, np.repeat(X[:1], n - k, 0)])
        out.append(np.asarray(f(jnp.asarray(x)))[:k])
    return np.concatenate(out)


def run_profile(name, prof, kind, rng, n, do_mp):
    if kind == "nfw":
        pc = NE.params_of(prof)
        c, q, phi, scale = pc["c"], pc["q"], pc["phi"], pc["rs"]
        ra_rs = None
    else:
        _, q, phi = PE.ellip_q_phi(prof.ell_comps)
        c, scale = tuple(float(v) for v in prof.centre), float(prof.rs)
        ra_rs = float(prof.ra) / scale if float(prof.ra) > 0 else None
    cats = categories(rng, kind, q, n, ra_rs)
    lnp, lj, lJ, lH = library_fns(prof)
    pf, pJ, pH = project_fns(prof)
    res = {
        "class": type(prof).__name__,
        "q": q,
        "phi_deg": phi,
        "scale_arcsec": scale,
        "centre": c,
        "categories": {},
    }
    for cname, F in cats.items():
        X = to_sky(F, c, phi, scale)
        row = {}
        t0 = time.time()
        with np.errstate(all="ignore"):
            vp = chunks(pf, X)
            row["values_libnumpy_vs_project"] = stats(lnp(X), vp, F, scale)
            row["values_libjax_vs_project"] = stats(chunks(lj, X), vp, F, scale)
            Jp = chunks(pJ, X, 2000)
            row["jacfwd_libjax_vs_project"] = stats(chunks(lJ, X, 2000), Jp, F, scale)
            try:
                row["analytic_jac_lib_vs_project_jacfwd"] = stats(
                    lib_analytic_jac(prof, X, kind, phi), Jp, F, scale
                )
            except Exception as ex:  # report, do not hide
                row["analytic_jac_lib_vs_project_jacfwd"] = {"error": repr(ex)[:300]}
            m = min(len(X), 3000)
            try:
                row["second_libjax_vs_project"] = stats(
                    chunks(lH, X[:m], 500), chunks(pH, X[:m], 500), F[:m], scale
                )
            except Exception as ex:
                row["second_libjax_vs_project"] = {"error": repr(ex)[:300]}
        row["seconds"] = time.time() - t0
        res["categories"][cname] = row
        print(
            name,
            cname,
            json.dumps(
                {
                    k: {
                        kk: v.get(kk)
                        for kk in (
                            "max_abs",
                            "max_rel",
                            "nan_or_inf_lib",
                            "nan_or_inf_ref",
                            "error",
                        )
                    }
                    for k, v in row.items()
                    if isinstance(v, dict)
                }
            ),
            flush=True,
        )
    if (
        do_mp
        and kind == "nfw"
        and c == (0.0, 0.0)
        and abs(phi) < 1e-12
        and pc["ks"] == 1.0
        and scale == 1.0
    ):
        res["mp"] = mp_checks(prof, q, cats, lnp, lj, lJ, lH, pf, pJ, pH, rng)
    return res


def mp_checks(prof, q, cats, lnp, lj, lJ, lH, pf, pJ, pH, rng):
    """Unit NFW, frame = sky (x along the major axis): vs r2_ref at dps 60 (values), jac_fd (Jacobian), hess_fd."""
    import mpmath as mp
    import r2_ref as RR

    out = {}
    pick = {
        k: v[rng.choice(len(v), size=min(len(v), nv), replace=False)]
        for k, v, nv in [(k, v, 60 if k.startswith("dense") else 40) for k, v in cats.items()]
    }
    for cname, F in pick.items():
        X = np.stack([F[:, 1], F[:, 0]], 1)  # (y, x) = (y', x')
        ref = []
        for x, y in F:
            try:
                if x == 0 and y == 0:
                    ax, ay = 0.0, 0.0
                else:
                    ax, ay = RR.closed_alpha(x, y, q, 60)
            except ZeroDivisionError:  # exactly at a focus: Keeton's integrals (regular)
                ax, ay = RR.keeton_alpha(x, y, q, 40)
            ref.append([float(ay), float(ax)])
        ref = np.array(ref)
        r = {
            "values_libnumpy_vs_mp": stats(lnp(X), ref, F, 1.0),
            "values_libjax_vs_mp": stats(chunks(lj, X), ref, F, 1.0),
            "values_project_vs_mp": stats(chunks(pf, X), ref, F, 1.0),
        }
        sel = [i for i, (x, y) in enumerate(F) if math.hypot(x, y) > 1e-9][:25]
        if sel:
            Jr = []
            for i in sel:
                x, y = F[i]
                h = 1e-12 * min(math.hypot(x, y), 1.0)
                if cname.startswith("focus"):
                    h = (
                        1e-3
                        * min(
                            math.hypot(x - math.copysign(math.sqrt(1 - q * q), x), y) or 1e-12, 1.0
                        )
                        + 1e-30
                    )
                J = RR.jac_fd(x, y, q, 60, h=h)  # J[i][j] = d alpha_i / d x_j, (x, y) order
                Jr.append(
                    [[float(J[1][1]), float(J[1][0])], [float(J[0][1]), float(J[0][0])]]
                )  # -> (y, x)
            Jr = np.array(Jr)
            Xs = X[sel]
            r["jac_libjax_vs_mp"] = stats(chunks(lJ, Xs), Jr, F[sel], 1.0)
            r["jac_project_vs_mp"] = stats(chunks(pJ, Xs), Jr, F[sel], 1.0)
            try:
                r["analytic_jac_lib_vs_mp"] = stats(
                    lib_analytic_jac(prof, Xs, "nfw"), Jr, F[sel], 1.0
                )
            except Exception as ex:
                r["analytic_jac_lib_vs_mp"] = {"error": repr(ex)[:300]}
            sel2 = sel[:8]
            Hr = []
            for i in sel2:
                x, y = F[i]
                H = RR.hess_fd(
                    x, y, q, 80, h=1e-6 * min(math.hypot(x, y), 1.0)
                )  # H[i][j][k] (x, y) order
                idx = [1, 0]
                Hr.append(
                    [
                        [[float(H[idx[a]][idx[b]][idx[c]]) for c in range(2)] for b in range(2)]
                        for a in range(2)
                    ]
                )
            Hr = np.array(Hr)
            r["second_libjax_vs_mp"] = stats(chunks(lH, X[sel2]), Hr, F[sel2], 1.0)
            r["second_project_vs_mp"] = stats(chunks(pH, X[sel2]), Hr, F[sel2], 1.0)
        out[cname] = r
        print(
            "mp",
            cname,
            json.dumps(
                {
                    k: (v.get("max_abs"), v.get("max_rel"), v.get("nan_or_inf_lib"))
                    for k, v in r.items()
                }
            ),
            flush=True,
        )
    return out


def profiles():
    P = []
    for q in (0.2, 0.5, 0.9, 0.999, 1 - 2e-8):
        eps = (1 - q) / (1 + q)
        P.append(
            (
                f"NFW_unit_q{q:.8g}",
                ag.mp.NFW(centre=(0.0, 0.0), ell_comps=(0.0, eps), kappa_s=1.0, scale_radius=1.0),
                "nfw",
            )
        )
    P.append(
        (
            "NFW_general",
            ag.mp.NFW(centre=(1.3, -2.1), ell_comps=(0.2, -0.15), kappa_s=0.3, scale_radius=25.0),
            "nfw",
        )
    )
    P.append(
        (
            "NFWMCRLudlow_cluster",
            ag.mp.NFWMCRLudlow(
                centre=(0.5, 0.3),
                ell_comps=(-0.1, 0.25),
                mass_at_200=1e15,
                redshift_object=0.3,
                redshift_source=3.0,
            ),
            "nfw",
        )
    )
    P.append(
        (
            "NFWMCRLudlow_q1-1e-9",
            ag.mp.NFWMCRLudlow(
                centre=(0.0, 0.0),
                ell_comps=(5e-10, 0.0),
                mass_at_200=3e14,
                redshift_object=0.3,
                redshift_source=3.0,
            ),
            "nfw",
        )
    )
    P.append(
        (
            "dPIEMassB0_cored",
            ag.mp.dPIEMassB0(centre=(0.4, -0.7), ell_comps=(0.1, 0.2), ra=0.5, rs=30.0, b0=15.0),
            "dpie",
        )
    )
    P.append(
        (
            "dPIEMassB0_zero_core",
            ag.mp.dPIEMassB0(centre=(-1.0, 2.0), ell_comps=(-0.15, 0.05), ra=0.0, rs=20.0, b0=2.0),
            "dpie",
        )
    )
    P.append(
        (
            "dPIEMassB0_near_round",
            ag.mp.dPIEMassB0(centre=(0.0, 0.0), ell_comps=(1e-7, 0.0), ra=0.2, rs=10.0, b0=5.0),
            "dpie",
        )
    )
    P.append(
        (
            "dPIEMassB0_q0.25",
            ag.mp.dPIEMassB0(centre=(0.0, 0.0), ell_comps=(0.0, 0.6), ra=0.3, rs=40.0, b0=10.0),
            "dpie",
        )
    )
    P.append(
        (
            "dPIEMass_sigma",
            ag.mp.dPIEMass(
                centre=(0.2, 0.1),
                ellipticity=0.4,
                angle_pos=30.0,
                sigma=800.0,
                r_core=10.0,
                r_cut=500.0,
                redshift_object=0.39,
                redshift_source=3.0,
            ),
            "dpie",
        )
    )
    return P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--mp", type=int, default=1)
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    rng = np.random.default_rng(20261202)
    t0 = time.time()
    out = {
        "autogalaxy": ag.__file__,
        "galaxy_commit": os.environ.get("PSR_GALAXY_COMMIT"),
        "jax": jax.__version__,
        "n_dense": a.n,
        "profiles": {},
    }
    for name, prof, kind in profiles():
        if a.only and a.only not in name:
            continue
        try:
            out["profiles"][name] = run_profile(name, prof, kind, rng, a.n, bool(a.mp))
        except Exception as ex:
            import traceback

            out["profiles"][name] = {"error": traceback.format_exc()[-1500:]}
            print(name, "ERROR", repr(ex), flush=True)
    out["seconds"] = time.time() - t0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1, default=float))
    print("wrote", OUT, f"{out['seconds']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
