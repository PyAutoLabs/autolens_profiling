# RESEARCH PROTOTYPE (point_solver_robust, 2026-11-28 to 2026-12-03), not library code: kept because it is the
# code the evidence in results/cluster/image_plane/point_solver/ was produced with. The library version is
# al.CertifiedPointSolver (PyAutoLens#909). See scripts/cluster/image_plane/point_solver/README.md.
"""Task 4 (2026-12-02): the centre of an elliptical NFW in the finish. Brute-force image finding (dense Newton from a
uniform lattice over the field plus a log-polar lattice round the NFW centre down to 1e-10"), without the certified
solver, on a few elliptical-NFW cluster- and galaxy-scale lenses. For every image near the NFW centre: distance,
magnification, and what the certified finish would need to resolve it (ball test radius; whether the cell is provably
faint). Writes results/elliptical_nfw/centre.json.

    python nfw_elliptical_centre.py
"""

from __future__ import annotations

import sys as _sys  # noqa: E402  (autolens_profiling: the harness folder holds _paths.py)

_sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import _paths  # noqa: E402,F401  (harness, prototype/ and _oracle on sys.path)

import json
import math
import time
from pathlib import Path

import numpy as np

import jax
import jax.numpy as jnp

import nfw_elliptical as NE

jax.config.update("jax_enable_x64", True)
OUT = __import__("_paths").RESULTS / "elliptical_nfw"


def sie_defl(c, q, phi, b, X):
    """Library Isothermal (einstein_radius b), JAX, (N,2) (y, x)."""
    dy, dx = X[:, 0] - c[0], X[:, 1] - c[1]
    ph = math.radians(phi)
    cs, sn = math.cos(ph), math.sin(ph)
    xr, yr = cs * dx + sn * dy, -sn * dx + cs * dy
    e = math.sqrt(1 - q * q)
    psi = jnp.sqrt(q * q * xr * xr + yr * yr)
    psi = jnp.where(psi == 0, 1e-300, psi)
    f = 2 * b * q / ((1 + q) * e)
    ax, ay = f * jnp.arctan(e * xr / psi), f * jnp.arctanh(e * yr / psi)
    return jnp.stack([sn * ax + cs * ay, cs * ax - sn * ay], -1)


def pie_defl(c, q, phi, core, amp, X):
    import pie_elliptical as PE

    return PE.pie_defl(
        jnp.asarray([c]),
        jnp.asarray([q]),
        jnp.asarray([phi]),
        jnp.asarray([core]),
        jnp.asarray([amp]),
        X,
    )[0]


def make_model(spec):
    """spec: list of components; returns alpha(X) for X (N,2), and the NFW centre / scale radius."""
    comps = []
    for c in spec["comps"]:
        if c["kind"] == "nfw":
            comps.append(
                lambda X, c=c: NE.nfw_defl(
                    jnp.asarray([c["c"]]),
                    jnp.asarray([c["q"]]),
                    jnp.asarray([c["phi"]]),
                    jnp.asarray([c["ks"]]),
                    jnp.asarray([c["rs"]]),
                    X,
                )[0]
            )
        elif c["kind"] == "sie":
            comps.append(lambda X, c=c: sie_defl(c["c"], c["q"], c["phi"], c["b"], X))
        elif c["kind"] == "pie":
            comps.append(lambda X, c=c: pie_defl(c["c"], c["q"], c["phi"], c["core"], c["amp"], X))
        elif c["kind"] == "shear":
            comps.append(
                lambda X, c=c: jnp.stack(
                    [c["g2"] * X[:, 1] - c["g1"] * X[:, 0], c["g1"] * X[:, 1] + c["g2"] * X[:, 0]],
                    -1,
                )
            )
    return lambda X: sum(f(X) for f in comps)


def solve_brute(alpha, beta, field, h, centre, n_iter=60):
    """Dense Newton: starts on a uniform lattice (spacing h over +-field) and a log-polar lattice round `centre`."""
    g = np.arange(-field, field + h / 2, h)
    Y, Xg = np.meshgrid(g, g, indexing="ij")
    starts = [np.stack([Y.ravel(), Xg.ravel()], 1)]
    rr = np.exp(np.linspace(math.log(1e-10), math.log(max(5.0, 4 * h)), 140))
    th = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    R, T = np.meshgrid(rr, th, indexing="ij")
    starts.append(
        np.stack(
            [centre[0] + R.ravel() * np.sin(T.ravel()), centre[1] + R.ravel() * np.cos(T.ravel())],
            1,
        )
    )
    X0 = jnp.asarray(np.concatenate(starts))
    b = jnp.asarray(beta)

    def F(x):
        return x - alpha(x[None])[0] - b

    J = jax.vmap(jax.jacfwd(F))
    Fv = jax.vmap(F)

    @jax.jit
    def step(x):
        f = Fv(x)
        A = J(x)
        det = A[:, 0, 0] * A[:, 1, 1] - A[:, 0, 1] * A[:, 1, 0]
        dx0 = (A[:, 1, 1] * f[:, 0] - A[:, 0, 1] * f[:, 1]) / det
        dx1 = (-A[:, 1, 0] * f[:, 0] + A[:, 0, 0] * f[:, 1]) / det
        d = jnp.stack([dx0, dx1], -1)
        n = jnp.sqrt((d**2).sum(-1))[:, None]
        d = jnp.where(n > h, d * h / n, d)  # damped: at most one lattice step
        return x - d

    x = X0
    for _ in range(n_iter):
        x = step(x)
    x = np.asarray(x)
    f = np.asarray(Fv(jnp.asarray(x)))
    ok = np.isfinite(x).all(1) & (np.hypot(*f.T) < 1e-10) & (np.abs(x).max(1) <= field)
    roots = []
    for p in x[ok][np.argsort(np.hypot(*(x[ok] - centre).T))]:
        if not any(np.hypot(*(p - r)) < 1e-7 * max(1.0, np.hypot(*(p - centre))) for r in roots):
            roots.append(p)
    roots = np.array(roots).reshape(-1, 2)
    if len(roots):
        A = np.asarray(J(jnp.asarray(roots)))
        mu = 1.0 / (A[:, 0, 0] * A[:, 1, 1] - A[:, 0, 1] * A[:, 1, 0])
        # a root exactly on the NFW centre: kappa is infinite there, so det A = +inf and mu = 0 (autodiff through the
        # kernel's double-where returns D alpha = 0 at that single point, which would give mu = 1)
        mu = np.where(np.hypot(*(roots - centre).T) == 0.0, 0.0, mu)
    else:
        mu = np.zeros(0)
    return roots, mu


def det_profile(alpha, centre, radii, n_th=72):
    """min and max over position angle of det(I - D alpha) at each radius from the NFW centre."""
    J = jax.vmap(jax.jacfwd(lambda x: x - alpha(x[None])[0]))
    th = np.linspace(0, 2 * np.pi, n_th, endpoint=False)
    out = []
    for r in radii:
        P = np.stack([centre[0] + r * np.sin(th), centre[1] + r * np.cos(th)], 1)
        A = np.asarray(J(jnp.asarray(P)))
        det = A[:, 0, 0] * A[:, 1, 1] - A[:, 0, 1] * A[:, 1, 0]
        out.append((float(det.min()), float(det.max())))
    return np.array(out)


def lenses():
    import autogalaxy as ag

    out = []
    # cluster-scale halo: NFW by mass and Ludlow concentration, z_l 0.3, z_s 2
    for m200, ell, name in (
        (1e15, (0.15, 0.1), "cluster_nfw_1e15"),
        (5e14, (0.3, -0.1), "cluster_nfw_5e14_q0.5"),
    ):
        try:
            p = ag.mp.NFWMCRLudlow(
                centre=(0.0, 0.0),
                ell_comps=ell,
                mass_at_200=m200,
                redshift_object=0.3,
                redshift_source=2.0,
            )
            ks, rs = float(p.kappa_s), float(p.scale_radius)
        except Exception as exc:  # noqa: BLE001
            print("NFWMCRLudlow failed:", exc)
            ks, rs = (0.35, 40.0) if m200 > 7e14 else (0.3, 30.0)
        q, _, phi = NE.q_e2_phi(ell)
        nfw = {"kind": "nfw", "c": (0.0, 0.0), "q": q, "phi": phi, "ks": ks, "rs": rs}
        out.append({"name": name + "_alone", "field": 60.0, "h": 0.5, "comps": [nfw]})
        out.append(
            {
                "name": name + "+BCG_SIE",
                "field": 60.0,
                "h": 0.5,
                "comps": [
                    nfw,
                    {"kind": "sie", "c": (0.3, -0.2), "q": 0.7, "phi": 30.0, "b": 2.0},
                    {"kind": "shear", "g1": 0.03, "g2": -0.02},
                ],
            }
        )
        out.append(
            {
                "name": name + "+BCG_cored_dPIE",
                "field": 60.0,
                "h": 0.5,
                "comps": [
                    nfw,
                    {
                        "kind": "pie",
                        "c": (0.0, 0.0),
                        "q": 0.7,
                        "phi": 30.0,
                        "core": 0.3,
                        "amp": 2.5,
                    },
                    {
                        "kind": "pie",
                        "c": (0.0, 0.0),
                        "q": 0.7,
                        "phi": 30.0,
                        "core": 30.0,
                        "amp": -2.5,
                    },
                ],
            }
        )
    # galaxy-scale: an NFW halo with a stellar SIE / cored stellar component
    for ks, rs, ell, name in (
        (0.25, 8.0, (0.1, 0.0), "galaxy_nfw"),
        (0.12, 15.0, (0.2, 0.1), "galaxy_nfw_low"),
    ):
        q, _, phi = NE.q_e2_phi(ell)
        nfw = {"kind": "nfw", "c": (0.0, 0.0), "q": q, "phi": phi, "ks": ks, "rs": rs}
        out.append({"name": name + "_alone", "field": 5.0, "h": 0.05, "comps": [nfw]})
        out.append(
            {
                "name": name + "+SIE",
                "field": 5.0,
                "h": 0.05,
                "comps": [
                    nfw,
                    {"kind": "sie", "c": (0.0, 0.0), "q": 0.8, "phi": 10.0, "b": 0.7},
                    {"kind": "shear", "g1": 0.02, "g2": 0.01},
                ],
            }
        )
        out.append(
            {
                "name": name + "+cored_PIE",
                "field": 5.0,
                "h": 0.05,
                "comps": [
                    nfw,
                    {
                        "kind": "pie",
                        "c": (0.0, 0.0),
                        "q": 0.8,
                        "phi": 10.0,
                        "core": 0.05,
                        "amp": 0.8,
                    },
                    {
                        "kind": "pie",
                        "c": (0.0, 0.0),
                        "q": 0.8,
                        "phi": 10.0,
                        "core": 5.0,
                        "amp": -0.8,
                    },
                ],
            }
        )
    return out


def main():
    import nfw_elliptical_bounds as NB

    t0 = time.time()
    rng = np.random.default_rng(7)
    res = []
    tab = NB.build_tables() if NB.TABLE_FILE.exists() else None
    for L in lenses():
        alpha = make_model(L)
        nfw = L["comps"][0]
        cen = np.array(nfw["c"])
        radii = nfw["rs"] * np.array([1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 3e-2, 0.1])
        dp = det_profile(alpha, cen, radii)
        # sources: random in a disc (radius 0.4 x field for clusters, 0.4" for galaxies) + near-axis betas
        bmax = 0.25 * L["field"] if L["field"] > 10 else 0.4
        betas = [(0.0, 0.0), (1e-6, 0.0), (1e-3, 2e-3), (1e-2, -1e-2), (0.1, 0.05)]
        for _ in range(8):
            r, t = bmax * math.sqrt(rng.uniform()), rng.uniform(0, 2 * math.pi)
            betas.append((r * math.sin(t), r * math.cos(t)))
        rows = []
        for beta in betas:
            roots, mu = solve_brute(alpha, np.array(beta), L["field"], L["h"], cen)
            dist = np.hypot(*(roots - cen).T) if len(roots) else np.zeros(0)
            k = int(np.argmin(dist)) if len(dist) else -1
            row = {
                "beta": beta,
                "n_images": int(len(roots)),
                "n_bright": int((np.abs(mu) > 0.1).sum()),
                "central_dist": float(dist[k]) if k >= 0 else None,
                "central_mu": float(mu[k]) if k >= 0 else None,
            }
            if k >= 0 and tab is not None:
                # ball test: M_ball(x0 - rho) rho ||A^-1|| <= 1/2 needs rho; NFW piece only (lower bound on what is needed)
                p = {
                    "q": jnp.asarray([nfw["q"]]),
                    "ks": jnp.asarray([nfw["ks"]]),
                    "rs": jnp.asarray([nfw["rs"]]),
                }
                B = NB.NfweBounds(tab)
                x0 = dist[k]
                ainv = (
                    abs(mu[k]) * 2.0
                )  # ||A^-1|| <= |mu| ||A|| (2x2: ||A^-1|| = ||A|| / |det|); use ||A|| ~ 2 as a scale
                rho = x0 / 2
                for _ in range(80):
                    Mb = float(B.M_up(p, jnp.asarray([[x0 - rho]]))[0, 0])
                    if Mb * rho * ainv <= 0.5:
                        break
                    rho /= 2
                row["ball_rho_needed"] = rho
                row["ball_rho_over_dist"] = rho / x0
            rows.append(row)
        res.append(
            {
                "name": L["name"],
                "comps": L["comps"],
                "det_min_max_by_radius": {f"{r:.3g}": v.tolist() for r, v in zip(radii, dp)},
                "sources": rows,
            }
        )
        c = [r for r in rows]
        print(
            f"{L['name']}: ks {nfw['ks']:.3g} rs {nfw['rs']:.3g} q {nfw['q']:.3f} | det(min,max) at 1e-6 rs {dp[3]} at 1e-2 rs {dp[6]}"
        )
        for r in rows:
            print(
                f"   beta {r['beta']}: {r['n_images']} images ({r['n_bright']} |mu|>0.1), nearest to NFW centre "
                f'{r["central_dist"]:.3g}" mu {r["central_mu"]:.3g}'
                + (
                    f", ball rho needed {r.get('ball_rho_over_dist', float('nan')):.2g} x dist"
                    if "ball_rho_over_dist" in r
                    else ""
                )
            )
    (OUT / "centre.json").write_text(
        json.dumps({"lenses": res, "seconds": time.time() - t0}, indent=1, default=float)
    )


if __name__ == "__main__":
    main()
