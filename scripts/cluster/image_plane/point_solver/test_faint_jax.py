"""Phase 3 property test of the proven-faint class (solver_certified_jax.faint_cells).

usage: python test_faint_jax.py [--models 200] [--cells 400] [--mu 0.1,0.3,1.0]

Claim under test: a cell classified faint at mu_min holds no point x with |mu(x)| >= mu_min in the EXACT
model (|det A(x)| > 1 / mu_min everywhere in the cell). Since every point of the cell is the root for
beta = beta(x), this is the same as planting a root anywhere in the cell.

Models (half each): cluster-like (test_cut_jax.random_model: cored dPIE host + shear + 2 zero-core dPIE + SIS
+ SIE + cored dPIE members) and galaxy-like (SIE b U(0.5, 3)", q U(0.2, 0.98), shear components U(-0.2, 0.2),
and with probability 1/2 an SIS subhalo b U(0.005, 0.1)" within 2"). Distance ratio r U(0.5, 1).
Cells: equilateral, random orientation, side log-U(1e-3, 0.05)" (the final-cell scale), around a random
zero-core centre; 30 % contain the centre, the rest at a gap log-U(1e-4, 1) x the profile's b.
For every cell classified faint: |det A| of the exact model (the SIE without its 1e-16 regulariser, by
autodiff) at 231 barycentric points + the 3 vertices + 40 points at r log-U(1e-7, cell size) from the centre
when the cell contains it. A point with |det A| <= 1 / mu_min is a VIOLATION. The same with the implemented
model is reported separately. mu_min = 0 must classify nothing.

Writes results/certified_jax_faint_property.json and appends to results/_progress_certified_jax.md.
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
import test_cut_jax as TC

OUT = cs.RESULTS / "certified_jax_faint_property.json"


def galaxy_model(rng):
    q = float(rng.uniform(0.2, 0.98))
    ang = float(rng.uniform(0, 180))
    fac = (1 - q) / (1 + q)
    profs = [
        al.mp.Isothermal(
            centre=tuple(rng.uniform(-0.3, 0.3, 2)),
            einstein_radius=float(rng.uniform(0.5, 3)),
            ell_comps=(
                fac * math.sin(2 * math.radians(ang)),
                fac * math.cos(2 * math.radians(ang)),
            ),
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


def zero_core(profs):
    out = []
    for p in profs:
        n = type(p).__name__
        if n == "IsothermalSph":
            out.append((np.asarray(p.centre, float), float(p.einstein_radius)))
        elif n == "Isothermal":
            out.append((np.asarray(p.centre, float), float(p.einstein_radius)))
        elif n == "dPIEMassB0Sph" and float(p.ra) == 0.0:
            out.append((np.asarray(p.centre, float), float(p.b0)))
    return out


def cells(rng, c, b, n):
    s = 10 ** rng.uniform(-3, math.log10(0.05), n)
    R = s / math.sqrt(3)
    th = rng.uniform(0, 2 * np.pi, n)
    contain = rng.uniform(size=n) < 0.3
    gap = b * 10 ** rng.uniform(-4, 0, n)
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
        inside = np.einsum("nk,nkd->nd", lam, V[contain])
        V[contain] += (c - inside)[:, None, :]
    return V, s, contain


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=int, default=200)
    ap.add_argument("--cells", type=int, default=400)
    ap.add_argument("--mu", default="0.1,0.3,1.0")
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
    SJ.set_centre_workarounds(a.workarounds)
    OUT = OUT.with_name(OUT.stem + a.suffix + OUT.suffix)
    mus = [float(v) for v in a.mu.split(",")]
    rng = np.random.default_rng(20261130)
    bnd = SJ.Bounds(SJ.build_tables(), mode="jax", repaired=True)
    lam_grid = np.array(
        [(1 - i / 20 - j / 20, i / 20, j / 20) for i in range(21) for j in range(21 - i)]
    )

    @jax.jit
    def classify(params, V, ratio, mu):
        sing = SJ.singular_setup(params, bnd, {})
        f, parts = SJ.faint_cells(params, bnd, sing, V, ratio, mu, return_parts=True)
        return f, parts["code"], parts["dist"], parts["rho"]

    def alpha_exact(params, X):
        a_ = SJ.defl_B(params, X)
        if params["sie"]["b"].shape[0]:
            a_ = a_ + TC.sie_exact_minus_impl(params, X)
        return a_

    @jax.jit
    def absdet(params, X, ratio):
        def one(x, exact):
            f = (
                (lambda z: z - ratio * alpha_exact(params, z[None])[0])
                if exact
                else (lambda z: z - ratio * SJ.defl_B(params, z[None])[0])
            )
            J = jax.jacfwd(f)(x)
            return jnp.abs(J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0])

        return jax.vmap(lambda x: one(x, True))(X), jax.vmap(lambda x: one(x, False))(X)

    st = {
        f"{m:g}": {
            "cells": 0,
            "faint": 0,
            "points_checked": 0,
            "violations_exact": 0,
            "violations_implemented": 0,
            "min_ratio_detmin_over_threshold": None,
            "faint_by_family": {"sis": 0, "sie": 0, "dpie0": 0},
            "cells_by_family": {"sis": 0, "sie": 0, "dpie0": 0},
            "examples": [],
        }
        for m in mus
    }
    st_zero = {"cells": 0, "faint": 0}
    t0 = time.time()
    for mi in range(a.models):
        profs = TC.random_model(rng) if mi % 2 == 0 else galaxy_model(rng)
        if (
            mi % 2 == 0
        ):  # keep the cluster SIE away from q = 1 (the exact-SIE reference divides by sqrt(1 - q^2))
            pass
        params = jax.tree_util.tree_map(jnp.asarray, SJ.params_from_profiles(profs, xp=np))
        if params["sie"]["q"].shape[0] and float(np.max(np.asarray(params["sie"]["q"]))) > 0.995:
            continue
        ratio = float(rng.uniform(0.5, 1.0))
        zc = zero_core(profs)
        k = rng.integers(0, len(zc), a.cells)
        Vs, cont, cen = [], [], []
        for j in range(len(zc)):
            nj = int((k == j).sum())
            if nj:
                V, s, c_ = cells(rng, zc[j][0], zc[j][1], nj)
                Vs.append(V)
                cont.append(c_)
                cen.append(np.repeat(zc[j][0][None], nj, 0))
        V, cont, cen = np.concatenate(Vs), np.concatenate(cont), np.concatenate(cen)
        f0 = np.asarray(classify(params, jnp.asarray(V), ratio, 0.0)[0])
        st_zero["cells"] += len(V)
        st_zero["faint"] += int(f0.sum())
        for m in mus:
            S = st[f"{m:g}"]
            f, code, dist, rho = [np.asarray(v) for v in classify(params, jnp.asarray(V), ratio, m)]
            names = np.array(["sis", "sie", "dpie0"])[code]
            for nm in ("sis", "sie", "dpie0"):
                S["cells_by_family"][nm] += int((names == nm).sum())
                S["faint_by_family"][nm] += int((f & (names == nm)).sum())
            S["cells"] += len(V)
            S["faint"] += int(f.sum())
            idx = np.nonzero(f)[0]
            if not len(idx):
                continue
            pts, owner = [], []
            for i in idx:
                P = [lam_grid @ V[i], V[i]]
                if cont[i]:
                    rr = 10 ** rng.uniform(-7, math.log10(max(rho[i], 2e-7)), 40)
                    tt = rng.uniform(0, 2 * np.pi, 40)
                    Q = cen[i] + rr[:, None] * np.stack([np.sin(tt), np.cos(tt)], 1)
                    from solver_proto import inside_mask

                    ok = np.array([inside_mask(V[i : i + 1], q_)[0] for q_ in Q])
                    P.append(Q[ok])
                P = np.concatenate(P)
                pts.append(P)
                owner.append(np.full(len(P), i))
            pts, owner = np.concatenate(pts), np.concatenate(owner)
            dE, dI = [np.asarray(v) for v in absdet(params, jnp.asarray(pts), ratio)]
            okE, okI = np.isfinite(dE), np.isfinite(dI)
            thr = 1.0 / m
            S["points_checked"] += int(okE.sum())
            bad = okE & (dE <= thr)
            S["violations_exact"] += int(bad.sum())
            S["violations_implemented"] += int((okI & (dI <= thr)).sum())
            r_ = float((dE[okE] / thr).min()) if okE.any() else None
            if r_ is not None:
                S["min_ratio_detmin_over_threshold"] = (
                    r_
                    if S["min_ratio_detmin_over_threshold"] is None
                    else min(S["min_ratio_detmin_over_threshold"], r_)
                )
            for jb in np.nonzero(bad | (okI & (dI <= thr)))[0][:5]:
                if len(S["examples"]) < 20:
                    i = owner[jb]
                    S["examples"].append(
                        {
                            "model": mi,
                            "family": names[i],
                            "x": pts[jb].tolist(),
                            "absdet_exact": float(dE[jb]),
                            "absdet_impl": float(dI[jb]),
                            "r_from_centre": float(np.hypot(*(pts[jb] - cen[i]))),
                            "cell": V[i].tolist(),
                        }
                    )
        if (mi + 1) % 20 == 0:
            print(
                f"model {mi + 1}: "
                + "; ".join(
                    f"mu {k_}: faint {v['faint']}/{v['cells']} viol {v['violations_exact']} "
                    f"(impl {v['violations_implemented']})"
                    for k_, v in st.items()
                )
                + f"; mu 0: faint {st_zero['faint']} ({time.time() - t0:.0f}s)",
                flush=True,
            )
    out = {
        "mu": st,
        "mu_0": st_zero,
        "models": a.models,
        "cells_per_model": a.cells,
        "wall_s": time.time() - t0,
    }
    OUT.write_text(json.dumps(out, indent=1, default=float))
    msg = (
        f"[{'workarounds ON' if a.workarounds else 'phase-4 code'}{(', ' + OUT.name) if a.suffix else ''}] faint property: "
        + "; ".join(
            f"mu_min {k_}: {v['faint']}/{v['cells']} cells faint, {v['points_checked']} points, "
            f"exact-model |mu| >= mu_min: {v['violations_exact']} (implemented {v['violations_implemented']}), "
            f"min |det|/(1/mu_min) {v['min_ratio_detmin_over_threshold']}"
            for k_, v in st.items()
        )
        + f"; mu_min 0: {st_zero['faint']}/{st_zero['cells']} faint"
    )
    print(msg)
    with open(cs.RESULTS / "_progress_certified_jax.md", "a") as fh:
        fh.write(f"- {time.strftime('%H:%M')} {msg}\n")


if __name__ == "__main__":
    main()
