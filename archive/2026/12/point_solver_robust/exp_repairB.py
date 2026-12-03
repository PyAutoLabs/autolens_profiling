"""Phase 7 part B (2026-11-30): which extra Newton starts recover the planted images lost in flagged solves?

For every lost plant diagnosed by run_phase7.planted (results/phase7/planted_<set>__<cfg><tag>.json), rebuild the
problem, re-solve its source alone (the search is per source, so the final cells are the same), take the Newton cell
that contains the plant and try start sets inside that cell with the finish's own Newton (same F, Jacobian, step cap
2 s_stop, n_newton steps, convergence |F| < 1e-8" and step < 1e-7"). Recovered = some start converges to within the
planted check's match of the plant.

usage: python exp_repairB.py <set> <cfg> <tag>
"""
from __future__ import annotations

import json
import sys

import numpy as np
import jax
import jax.numpy as jnp

import run_phase7 as R7
import run_certified_jax as rcj
import solver_certified_jax as SJ
import test_review_fixes as TR
import bounds as B


def starts(V, kind):
    a, b, c = V
    g = (a + b + c) / 3
    mids = [(a + b) / 2, (b + c) / 2, (c + a) / 2]
    if kind == "centroid":
        return [g]
    if kind == "v3m3":
        return [a, b, c] + mids
    if kind == "v3m3c4":
        ch = [(a + mids[0] + mids[2]) / 3, (mids[0] + b + mids[1]) / 3, (mids[2] + mids[1] + c) / 3, sum(mids) / 3]
        return [a, b, c] + mids + ch
    if kind == "sub16":
        P = []
        for i in range(4):
            for j in range(4 - i):
                for up in (0, 1):
                    if up and i + j > 2:
                        continue
                    # barycentric sub-triangle centroids on a 4-subdivision
                    if not up:
                        w = np.array([[i, j], [i + 1, j], [i, j + 1]], float) / 4
                    else:
                        w = np.array([[i + 1, j], [i, j + 1], [i + 1, j + 1]], float) / 4
                    wc = w.mean(0)
                    P.append(a + wc[0] * (b - a) + wc[1] * (c - a))
        return P
    if kind == "grid7":
        P = []
        for i in range(7):
            for j in range(7 - i):
                u, v = (i + 0.5) / 7.5, (j + 0.5) / 7.5
                P.append(a + u * (b - a) + v * (c - a))
        return P
    raise ValueError(kind)


from functools import partial


@partial(jax.jit, static_argnums=(4, 5))
def newton_many(params, beta, ratio, P, n_newton, max_step):
    def F(x):
        return x - ratio * SJ.defl_B(params, x[None])[0] - beta

    def newton(x0):
        def body(_, x):
            J = jax.jacfwd(F)(x)
            r = F(x)
            det = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
            det = jnp.where(det == 0, 1e-300, det)
            dx = -jnp.stack([(J[1, 1] * r[0] - J[0, 1] * r[1]) / det, (-J[1, 0] * r[0] + J[0, 0] * r[1]) / det])
            L = jnp.sqrt((dx * dx).sum())
            dx = dx * jnp.minimum(1.0, max_step / jnp.maximum(L, 1e-300))
            xn = x + dx
            return jnp.where(jnp.all(jnp.isfinite(xn)), xn, x)
        x = jax.lax.fori_loop(0, n_newton, body, x0)
        J = jax.jacfwd(F)(x)
        r = F(x)
        det = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
        dets = jnp.where(det == 0, 1e-300, det)
        dx = jnp.stack([(J[1, 1] * r[0] - J[0, 1] * r[1]) / dets, (-J[1, 0] * r[0] + J[0, 0] * r[1]) / dets])
        res, step = jnp.sqrt((r * r).sum()), jnp.sqrt((dx * dx).sum())
        conv = jnp.isfinite(res) & (res < SJ.RES_TOL) & (step < SJ.STEP_TOL) & jnp.isfinite(det) & (det != 0)
        return x, conv, 1.0 / dets
    return jax.vmap(newton)(P)


@partial(jax.jit, static_argnums=(5, 6))
def newton_polar(params, beta, ratio, c, P, n_newton, max_step):
    """Newton in (log rho, phi) about the zero-core centre c (the isothermal singularity is smooth in these
    coordinates), then the Cartesian convergence test of the finish at the end point."""
    def X(z):
        return c + jnp.exp(z[0]) * jnp.stack([jnp.sin(z[1]), jnp.cos(z[1])])

    def F(x):
        return x - ratio * SJ.defl_B(params, x[None])[0] - beta

    def G(z):
        return F(X(z))

    def one(z0):
        def body(_, z):
            J = jax.jacfwd(G)(z)
            r = G(z)
            det = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
            det = jnp.where(det == 0, 1e-300, det)
            dz = -jnp.stack([(J[1, 1] * r[0] - J[0, 1] * r[1]) / det, (-J[1, 0] * r[0] + J[0, 0] * r[1]) / det])
            L = jnp.sqrt((dz * dz).sum())
            dz = dz * jnp.minimum(1.0, 1.0 / jnp.maximum(L, 1e-300))      # at most a factor e in rho / 1 rad per step
            zn = z + dz
            return jnp.where(jnp.all(jnp.isfinite(zn)), zn, z)
        z = jax.lax.fori_loop(0, n_newton, body, z0)
        x = X(z)
        J = jax.jacfwd(F)(x)
        r = F(x)
        det = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
        dets = jnp.where(det == 0, 1e-300, det)
        dx = jnp.stack([(J[1, 1] * r[0] - J[0, 1] * r[1]) / dets, (-J[1, 0] * r[0] + J[0, 0] * r[1]) / dets])
        res, step = jnp.sqrt((r * r).sum()), jnp.sqrt((dx * dx).sum())
        conv = jnp.isfinite(res) & (res < SJ.RES_TOL) & (step < SJ.STEP_TOL) & jnp.isfinite(det) & (det != 0)
        return x, conv, 1.0 / dets
    return jax.vmap(one)(P)


def zero_centres(params):
    zc = [np.asarray(params["sis"]["c"]).reshape(-1, 2), np.asarray(params["sie"]["c"]).reshape(-1, 2)]
    pdp = params["dpie"]
    if np.asarray(pdp["b0"]).shape[0]:
        zc.append(np.asarray(pdp["c"])[np.asarray(pdp["ra"]) == 0].reshape(-1, 2))
    return np.concatenate(zc)


import os
QUICK = bool(os.environ.get("REPAIRB_QUICK"))
POLAR = ((6, 8, 30), (8, 12, 40)) if not QUICK else ((3, 4, 20), (4, 6, 20), (4, 6, 30), (6, 8, 20), (6, 8, 30), (8, 12, 40))


def main(name, cfg, tag):
    f = R7.OUT / f"planted_{name}__{cfg}{tag}.json"
    D = json.loads(f.read_text())["diagnoses"]
    probs, scale = R7.set_problems(name)
    byl = {p.label: p for p in probs}
    K, s_stop, opts = rcj.parse_config(cfg)
    cj = SJ.CertifiedJax(probs[0].field, scale, s_stop=s_stop, K=K, backend="B", tables=SJ.build_tables(), **opts)
    max_step = 2.0 * max(s_stop, 1e-4)
    kinds = [("centroid", 12), ("centroid", 50), ("v3m3", 12), ("v3m3", 30), ("v3m3c4", 12), ("v3m3c4", 30), ("sub16", 12),
             ("sub16", 30), ("grid7", 30)] if not QUICK else [("centroid", 12), ("sub16", 30)]
    tally = {f"{k}_n{n}": 0 for k, n in kinds}
    rows = []
    for i, d in enumerate(D):
        if "slots" not in d:
            continue
        p = byl[d["label"]]
        profs = [q for q, _ in B.mass_profiles(p.lensmap)]
        ratio = rcj.ratio_of(p.lensmap)[0]
        params = TR.params_of(profs)
        t = np.asarray(d["theta"])
        b_, det = [np.asarray(v) for v in TR.beta_det(params, jnp.asarray(t[None]), jnp.asarray([ratio]))]
        res = TR.solve(cj, profs, b_, np.array([ratio]))
        nV, nv = res["newton_V"][0], res["newton_valid"][0]
        k = np.nonzero(R7._in_tri(nV, t) & nv)[0]
        if not len(k):
            rows.append({"label": d["label"], "error": "no cell"})
            continue
        V = nV[k[0]]
        match = max(1e-6, 1e-7 * (1 + abs(d["mu"])))
        row = {"label": d["label"], "cause": d["cause"], "mu": d["mu"]}
        for kind, n in kinds:
            P = jnp.asarray(np.array(starts(V, kind)))
            x, conv, mu = [np.asarray(v) for v in newton_many(params, jnp.asarray(b_[0]), jnp.float64(ratio), P, n, max_step)]
            ok = bool(np.any(conv & (np.hypot(*(x - t).T) <= match)))
            row[f"{kind}_n{n}"] = ok
            tally[f"{kind}_n{n}"] += int(ok)
        zc = zero_centres(params)
        g = V.mean(0)
        side = float(np.hypot(*(V[0] - V[1])))
        for nr, nphi, n in POLAR:
            key = f"polar{nr * nphi}_n{n}"
            ok = False
            if len(zc):
                dz = np.hypot(*(zc - g).T)
                jz = int(np.argmin(dz))
                if dz[jz] <= 2 * side:
                    rho = np.geomspace(1e-4 * side, 2 * side, nr)
                    phi = np.linspace(0, 2 * np.pi, nphi, endpoint=False)
                    Z = np.array([[np.log(r_), f_] for r_ in rho for f_ in phi])
                    x, conv, mu = [np.asarray(v) for v in newton_polar(params, jnp.asarray(b_[0]), jnp.float64(ratio),
                                                                         jnp.asarray(zc[jz]), jnp.asarray(Z), n, max_step)]
                    ok = bool(np.any(conv & (np.hypot(*(x - t).T) <= match)))
                    row[key + "_centre_dist"] = float(dz[jz])
            row[key] = ok
            tally[key] = tally.get(key, 0) + int(ok)
        rows.append(row)
        if i % 10 == 0:
            jax.clear_caches()
            cj._solve = jax.jit(cj._solve_impl, static_argnums=2)
    out = {"set": name, "config": cfg, "lost": len(D), "recovered": tally, "rows": rows}
    (R7.OUT / f"repairB_{name}{tag}{'_quick' if QUICK else ''}.json").write_text(json.dumps(out, indent=1, default=float))
    msg = f"part B start-set experiment {name} ({cfg}{tag}): {len(D)} lost plants; recovered by start set {json.dumps(tally)}"
    print(msg, flush=True)
    R7.progress(msg)


if __name__ == "__main__":
    main(*sys.argv[1:4])
