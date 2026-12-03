"""Property test of the singular-centre cut test (solver_certified_jax.cut_exclude).

usage: python test_cut_jax.py [--models 40] [--cells 400]

Random lenses: a smooth cluster host (cored dPIEMassB0Sph, ra U(1, 5)", rs 150", b0 U(8, 25)") + external
shear U(-0.1, 0.1), with members placed uniformly within 25" of the host centre:
  2 zero-core dPIEMassB0Sph (b0 U(0.02, 1)", rs max(5, 10 b0)), 1 IsothermalSph (b U(0.02, 1)"),
  1 Isothermal (b U(0.3, 2)", q U(0.3, 1), random angle), 1 cored dPIE member (ra 0.3 b0; regular, part of
  the "rest").
Distance ratio r_j U(0.5, 1). Cells: equilateral, random orientation, side log-U(1e-3, 0.5)", around a
random singular member: 30 % containing the centre (a tenth of them with the centre exactly on a vertex),
the rest at a gap log-U(1e-4, 20 sides).

Test 1 (planted roots): x uniform in the cell (and, for a third, at r log-U(1e-7, 1e-2)" from the centre
inside the cell), beta = beta(x). The cell holds a root, so excluding it is a VIOLATION.
Test 2 (dense search): beta = beta(x0) + offset (x0 in the cell, offset log-U(1e-6, 1e-1)" in a random
direction), so sources sit near the member's cut curve. For every EXCLUDED cell a dense local search
(861 barycentric points, Newton from the 12 best, 25 iterations) looks for a root inside the cell
(residual < 1e-9"). Any root found in an excluded cell is a VIOLATION, reported separately for |mu| > 0.1.

Writes results/certified_jax_cut_property.json and appends to results/_progress_certified_jax.md.
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import argparse
import json
import math
import time

import numpy as np

import solver_certified_jax as SJ
import jax
import jax.numpy as jnp

import autolens as al
import cases as cs

OUT = cs.RESULTS / "certified_jax_cut_property.json"


def random_model(rng):
    profs = [
        al.mp.dPIEMassB0Sph(
            centre=tuple(rng.normal(0, 0.5, 2)),
            ra=float(rng.uniform(1, 5)),
            rs=150.0,
            b0=float(rng.uniform(8, 25)),
        ),
        al.mp.ExternalShear(
            gamma_1=float(rng.uniform(-0.1, 0.1)), gamma_2=float(rng.uniform(-0.1, 0.1))
        ),
    ]
    pos = lambda: tuple(
        25
        * math.sqrt(rng.uniform())
        * np.array([math.sin(t := rng.uniform(0, 2 * np.pi)), math.cos(t)])
    )
    for _ in range(2):
        b0 = float(rng.uniform(0.02, 1))
        profs.append(al.mp.dPIEMassB0Sph(centre=pos(), ra=0.0, rs=max(5.0, 10 * b0), b0=b0))
    profs.append(al.mp.IsothermalSph(centre=pos(), einstein_radius=float(rng.uniform(0.02, 1))))
    q = float(rng.uniform(0.3, 1))
    ang = float(rng.uniform(0, 180))
    fac = (1 - q) / (1 + q)
    profs.append(
        al.mp.Isothermal(
            centre=pos(),
            ell_comps=(
                fac * math.sin(2 * math.radians(ang)),
                fac * math.cos(2 * math.radians(ang)),
            ),
            einstein_radius=float(rng.uniform(0.3, 2)),
        )
    )
    b0 = float(rng.uniform(0.05, 1))
    profs.append(al.mp.dPIEMassB0Sph(centre=pos(), ra=0.3 * b0, rs=max(5.0, 10 * b0), b0=b0))
    return profs


def sie_exact_minus_impl(params, X):
    """alpha_SIE(exact, no 1e-16 regulariser) - alpha_SIE(implemented) at X (N,2), summed over SIEs."""
    p = params["sie"]
    y, x = X[None, :, 0], X[None, :, 1]
    dy, dx = y - p["c"][:, None, 0], x - p["c"][:, None, 1]
    ph = jnp.deg2rad(p["phi"])[:, None]
    cs, sn = jnp.cos(ph), jnp.sin(ph)
    xr, yr = cs * dx + sn * dy, -sn * dx + cs * dy
    q, b = p["q"][:, None], p["b"][:, None]
    s = jnp.sqrt(1 - q * q)
    psi = jnp.sqrt(q * q * xr * xr + yr * yr)
    f = b * jnp.sqrt(q) / s * 0 + 2.0 * (b / (1.0 + q)) * q / s
    ay, ax = f * jnp.arctanh(s * yr / psi), f * jnp.arctan(s * xr / psi)
    ex = jnp.stack([(sn * ax + cs * ay).sum(0), (cs * ax - sn * ay).sum(0)], -1)
    ai = SJ.defl_B_parts(params, X)["sie"].sum(0)
    return ex - ai


def cells_around(rng, c, n):
    s = 10 ** rng.uniform(-3, math.log10(0.5), n)
    R = s / math.sqrt(3)
    th = rng.uniform(0, 2 * np.pi, n)
    contain = rng.uniform(size=n) < 0.3
    gap = s * 10 ** rng.uniform(-4, math.log10(20), n)
    phi = rng.uniform(0, 2 * np.pi, n)
    dist = np.where(contain, 0.0, R + gap)
    g = c + dist[:, None] * np.stack([np.sin(phi), np.cos(phi)], 1)
    V = g[:, None] + R[:, None, None] * np.stack(
        [
            np.stack([np.sin(th + k * 2 * np.pi / 3), np.cos(th + k * 2 * np.pi / 3)], 1)
            for k in range(3)
        ],
        1,
    )
    if contain.any():
        lam = rng.dirichlet([1, 1, 1], contain.sum())
        on_v = rng.uniform(size=contain.sum()) < 0.1
        lam[on_v] = np.eye(3)[rng.integers(0, 3, on_v.sum())]
        inside = np.einsum("nk,nkd->nd", lam, V[contain])
        V[contain] += (c - inside)[:, None, :]
    return V, s, contain


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=int, default=40)
    ap.add_argument("--cells", type=int, default=400, help="cells per model per test")
    ap.add_argument(
        "--phase3",
        action="store_true",
        help="test the phase-3 path: radial pre-test (skip_sie) OR "
        "hierarchical SIE directional test (sie_refine=4); also counts disagreements with the 720-sample test",
    )
    ap.add_argument(
        "--workarounds",
        action="store_true",
        help="phase 4: old-library centre workarounds ON (phase-3 behaviour)",
    )
    ap.add_argument(
        "--suffix",
        default="",
        help="phase 4: output file suffix (e.g. _p4), so earlier results are kept",
    )
    a = ap.parse_args()
    global OUT
    if a.phase3:
        OUT = cs.RESULTS / "certified_jax_cut_property_phase3.json"
    SJ.set_centre_workarounds(a.workarounds)
    OUT = OUT.with_name(OUT.stem + a.suffix + OUT.suffix)
    rng = np.random.default_rng(20261129)
    tables = SJ.build_tables()
    bnd = SJ.Bounds(tables, mode="jax", repaired=True)
    lam_grid = np.array(
        [(1 - i / 40 - j / 40, i / 40, j / 40) for i in range(41) for j in range(41 - i)]
    )
    stats = {
        "planted": {"cells": 0, "excluded": 0, "violations": 0, "examples": []},
        "dense": {
            "cells": 0,
            "excluded": 0,
            "roots_in_excluded": 0,
            "roots_in_excluded_mu_gt_0.1": 0,
            "examples": [],
        },
        "by_family_excluded": {"sis": 0, "sie": 0, "dpie0": 0},
        "by_family_cells": {"sis": 0, "sie": 0, "dpie0": 0},
    }
    t0 = time.time()

    @jax.jit
    def run_cut(params, V, beta, ratio):
        sing = SJ.singular_setup(params, bnd, {})
        g = V.mean(1)
        sel = SJ.sing_select(sing, g)
        s = jnp.sqrt(((V[:, 0] - V[:, 1]) ** 2).sum(-1))
        T = V - ratio * SJ.defl_B(params, V.reshape(-1, 2)).reshape(V.shape)
        tot, nz, tr, nr = bnd.eps_parts(params, {}, g, V, s, excl=sel["excl"])
        dfp = bnd.delta_fp(params, {}, 62.0, ratio, 7)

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
        ex_full = jax.vmap(one)(*args)
        if not a.phase3:
            return ex_full, sel["code"]
        ex_r = jax.vmap(lambda *z: one(*z, skip_sie=True))(*args)
        ex_h = jax.vmap(lambda *z: one(*z, sie_refine=4))(*args)
        ex = ex_r | ex_h
        return ex, sel["code"], ex_full, ex_r & ~ex_full

    @jax.jit
    def beta_of(params, X, ratio):
        return X - ratio * SJ.defl_B(params, X)

    def F(params, x, beta, ratio):
        return x - ratio * SJ.defl_B(params, x[None])[0] - beta

    @jax.jit
    def newton_many(params, x0, beta, ratio, cell_s):
        def one(x, b):
            def body(_, x):
                J = jax.jacfwd(F, argnums=1)(params, x, b, ratio)
                r = F(params, x, b, ratio)
                dx = -jnp.linalg.solve(J, r)
                L = jnp.sqrt((dx * dx).sum())
                dx = dx * jnp.minimum(1.0, cell_s / jnp.maximum(L, 1e-300))
                xn = x + dx
                return jnp.where(jnp.all(jnp.isfinite(xn)), xn, x)

            x = lax_fori(25, body, x)
            J = jax.jacfwd(F, argnums=1)(params, x, b, ratio)
            r = F(params, x, b, ratio)
            return x, jnp.sqrt((r * r).sum()), 1.0 / jnp.linalg.det(J)

        return jax.vmap(one)(x0, beta)

    from jax import lax

    def lax_fori(n, body, x):
        return lax.fori_loop(0, n, body, x)

    for m in range(a.models):
        profs = random_model(rng)
        params = jax.tree_util.tree_map(jnp.asarray, SJ.params_from_profiles(profs, xp=np))
        ratio = float(rng.uniform(0.5, 1.0))
        sing_c = [np.asarray(p.centre) for p in profs[2:6]]
        fam_of = ["dpie0", "dpie0", "sis", "sie"]
        for test in ("planted", "dense"):
            k = rng.integers(0, 4, a.cells)
            Vs, ss, cont = [], [], []
            for j in range(4):
                nj = int((k == j).sum())
                if nj:
                    V, s, c_ = cells_around(rng, sing_c[j], nj)
                    Vs.append(V)
                    ss.append(s)
                    cont.append(c_)
            V = np.concatenate(Vs)
            s = np.concatenate(ss)
            n = len(V)
            lam = rng.dirichlet([1, 1, 1], n)
            x = np.einsum("nk,nkd->nd", lam, V)
            if test == "planted":
                near = rng.uniform(size=n) < 1 / 3
                cnear = np.array(
                    [
                        sing_c[int(np.argmin([np.hypot(*(v.mean(0) - cc)) for cc in sing_c]))]
                        for v in V
                    ]
                )
                rr = 10 ** rng.uniform(-7, -2, n)
                tt = rng.uniform(0, 2 * np.pi, n)
                xn = cnear + rr[:, None] * np.stack([np.sin(tt), np.cos(tt)], 1)
                # keep only near-centre points that are inside their cell
                from solver_proto import inside_mask

                ok = np.array([inside_mask(V[i : i + 1], xn[i])[0] for i in range(n)])
                x = np.where((near & ok)[:, None], xn, x)
                beta = np.asarray(beta_of(params, jnp.asarray(x), ratio))
                beta_exact = beta - ratio * np.asarray(sie_exact_minus_impl(params, jnp.asarray(x)))
            else:
                off = 10 ** rng.uniform(-6, -1, n)
                tt = rng.uniform(0, 2 * np.pi, n)
                beta = np.asarray(beta_of(params, jnp.asarray(x), ratio)) + off[:, None] * np.stack(
                    [np.sin(tt), np.cos(tt)], 1
                )
            fin = np.all(np.isfinite(beta), 1)
            if test == "planted":
                fin &= np.all(np.isfinite(beta_exact), 1)
                beta_exact = beta_exact[fin]
            V, s, beta, x = V[fin], s[fin], beta[fin], x[fin]
            outc = run_cut(params, jnp.asarray(V), jnp.asarray(beta), ratio)
            ex, code = np.asarray(outc[0]), np.asarray(outc[1])
            if a.phase3:
                exf, rad_not_full = np.asarray(outc[2]), np.asarray(outc[3])
                stats.setdefault(
                    "phase3", {"p3_not_full": 0, "full_not_p3": 0, "radial_not_full": 0}
                )
                stats["phase3"]["p3_not_full"] += int((ex & ~exf).sum())
                stats["phase3"]["full_not_p3"] += int((exf & ~ex).sum())
                stats["phase3"]["radial_not_full"] += int(rad_not_full.sum())
            names = np.array(["sis", "sie", "dpie0"])[code]
            for nm in ("sis", "sie", "dpie0"):
                stats["by_family_cells"][nm] += int((names == nm).sum())
                stats["by_family_excluded"][nm] += int((ex & (names == nm)).sum())
            st = stats[test]
            st["cells"] += len(V)
            st["excluded"] += int(ex.sum())
            if test == "planted":
                bad = np.nonzero(ex)[0]
                st["violations"] += len(bad)
                exE = np.asarray(run_cut(params, jnp.asarray(V), jnp.asarray(beta_exact), ratio)[0])
                st["cells_exact_beta"] = st.get("cells_exact_beta", 0) + len(V)
                st["violations_exact_model_root"] = st.get("violations_exact_model_root", 0) + int(
                    exE.sum()
                )
                csel = np.array(
                    [
                        sing_c[int(np.argmin([np.hypot(*(v.mean(0) - cc)) for cc in sing_c]))]
                        for v in V
                    ]
                )
                for i in np.nonzero(ex | exE)[0][:10]:
                    st["examples"].append(
                        {
                            "model": m,
                            "cell": V[i].tolist(),
                            "x": x[i].tolist(),
                            "family": names[i],
                            "r_from_centre": float(np.hypot(*(x[i] - csel[i]))),
                            "side": float(s[i]),
                            "excluded_impl_beta": bool(ex[i]),
                            "excluded_exact_beta": bool(exE[i]),
                        }
                    )
            else:
                idx = np.nonzero(ex)[0]
                for i in idx:
                    P = lam_grid @ V[i]
                    b = np.asarray(beta_of(params, jnp.asarray(P), ratio))
                    res = np.hypot(*(b - beta[i]).T)
                    res = np.where(np.isfinite(res), res, np.inf)
                    best = np.argsort(res)[:12]
                    xr, rr, mu = newton_many(
                        params,
                        jnp.asarray(P[best]),
                        jnp.asarray(np.repeat(beta[i][None], len(best), 0)),
                        ratio,
                        float(s[i]),
                    )
                    xr, rr, mu = np.asarray(xr), np.asarray(rr), np.asarray(mu)
                    from solver_proto import inside_mask

                    hit = [
                        (j)
                        for j in range(len(best))
                        if rr[j] < 1e-9 and inside_mask(V[i : i + 1], xr[j])[0]
                    ]
                    if hit:
                        st["roots_in_excluded"] += 1
                        if any(abs(mu[j]) > 0.1 for j in hit):
                            st["roots_in_excluded_mu_gt_0.1"] += 1
                        if len(st["examples"]) < 10:
                            st["examples"].append(
                                {
                                    "model": m,
                                    "cell": V[i].tolist(),
                                    "beta": beta[i].tolist(),
                                    "family": names[i],
                                    "roots": [xr[j].tolist() for j in hit],
                                    "mu": [float(mu[j]) for j in hit],
                                }
                            )
        if (m + 1) % 10 == 0:
            print(
                f"model {m + 1}: planted {stats['planted']['excluded']}/{stats['planted']['cells']} excluded, violations "
                f"{stats['planted']['violations']}; dense {stats['dense']['excluded']}/{stats['dense']['cells']} excluded, roots in "
                f"excluded {stats['dense']['roots_in_excluded']} ({time.time() - t0:.0f}s)",
                flush=True,
            )
    stats["wall_s"] = time.time() - t0
    stats["models"] = a.models
    OUT.write_text(json.dumps(stats, indent=1, default=float))
    msg = (
        f"[{'workarounds ON' if a.workarounds else 'phase-4 code'}{(', ' + OUT.name) if a.suffix else ''}] "
        + ("[phase3 path] " if a.phase3 else "")
        + (
            f"cut-test property: planted roots {stats['planted']['cells']} cells, {stats['planted']['excluded']} excluded with the implemented-model "
            f"root, {stats['planted'].get('violations_exact_model_root')} with the exact-model root = VIOLATIONS; "
            f"dense search {stats['dense']['excluded']} excluded of {stats['dense']['cells']}, roots found in excluded cells "
            f"{stats['dense']['roots_in_excluded']} (|mu|>0.1: {stats['dense']['roots_in_excluded_mu_gt_0.1']})"
            + (
                f"; vs 720-sample test: phase3-only {stats['phase3']['p3_not_full']}, full-only {stats['phase3']['full_not_p3']}, radial-not-full {stats['phase3']['radial_not_full']}"
                if a.phase3
                else ""
            )
        )
    )
    print(msg, json.dumps({k: stats[k] for k in ("by_family_cells", "by_family_excluded")}))
    with open(cs.RESULTS / "_progress_certified_jax.md", "a") as fh:
        fh.write(f"- {time.strftime('%H:%M')} {msg}\n")


if __name__ == "__main__":
    main()
