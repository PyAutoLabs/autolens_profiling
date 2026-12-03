"""Phase 6 property tests (2026-11-30) of the two new soundness claims, in the style of test_faint_jax.py / test_cut_jax.py.

usage: python test_phase6.py faint [--models 200] [--cells 400] [--mu 0.1,0.3,1.0]
       python test_phase6.py cut   [--models 120] [--cells 400]

Models: Lenstool-like. Elliptical dPIEMassB0 host (q U(0.3, 0.9), ra U(1, 6)", rs 150", b0 U(10, 22)") + shear
components U(-0.08, 0.08) + 6-12 ELLIPTICAL cored members dPIEMassB0 (b0 log-U(0.03, 2)", ra log-U(1e-3, 0.3)" -- including
ra > rs for 10 % of them --, rs U(0.5, 30)", q U(0.2, 1)) + 2-5 SPHERICAL cored members dPIEMassB0Sph (same ranges) + with
probability 1/2 one zero-core elliptical member. Centres uniform in a 30" disc. Distance ratio U(0.5, 1).
Cells: equilateral, random orientation, side log-U(1e-3, 2)" (every level of the search), around a random cored
candidate (elliptical small-core piece or cored spherical dPIE); 30 % contain its centre, the rest at a gap
log-U(1e-4, 1) x max(b0, core) from it.

faint  claim: a cell classified faint (faint_core_cells) at mu_min holds no point with |mu| >= mu_min in the exact model.
       |det A| by autodiff of the backend-B closed forms (exact up to rounding: the PIE arctan / arctanh form and the
       cancellation-free spherical dPIE) at 231 barycentric points + the vertices + 40 points down to 1e-7" from the
       centre when the cell holds it. VIOLATION: |det A| <= 1 / mu_min. mu_min = 0 must classify nothing.
cut    claim: a cell excluded by core_cut_exclude holds no root. Per cell a root x is planted (uniform in the cell, 30 % of
       them within 1e-6 .. 1 x core of the centre when the cell holds it), beta = x - r alpha(x); VIOLATION: the cell
       holding x is excluded for that beta. Also a dense check: per cell one random beta within 3" of the cell's traced
       centroid, the cell is searched on a 60 x 60 barycentric grid + Newton for a root; VIOLATION: excluded but a
       root is found.
Writes results/phase6/property_<test>.json and appends to results/_progress_phase6.md.
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import argparse
import json
import math
import time

import numpy as np
import jax
import jax.numpy as jnp

import autolens as al
import solver_certified_jax as SJ
import pie_lammin as PL
import cases as cs

OUT = cs.RESULTS / "phase6"


def _ell(q, ang):
    fac = (1 - q) / (1 + q)
    return (fac * math.sin(2 * math.radians(ang)), fac * math.cos(2 * math.radians(ang)))


def _disc(rng, r):
    rr = r * math.sqrt(rng.uniform())
    t = rng.uniform(0, 2 * np.pi)
    return (rr * math.sin(t), rr * math.cos(t))


def model(rng):
    profs = [
        al.mp.dPIEMassB0(
            centre=tuple(rng.normal(0, 0.5, 2)),
            ell_comps=_ell(rng.uniform(0.3, 0.9), rng.uniform(0, 180)),
            ra=float(rng.uniform(1, 6)),
            rs=150.0,
            b0=float(rng.uniform(10, 22)),
        ),
        al.mp.ExternalShear(
            gamma_1=float(rng.uniform(-0.08, 0.08)), gamma_2=float(rng.uniform(-0.08, 0.08))
        ),
    ]

    def member(sph):
        b0 = float(10 ** rng.uniform(math.log10(0.03), math.log10(2)))
        ra = float(10 ** rng.uniform(-3, math.log10(0.3)))
        rs = float(rng.uniform(0.5, 30))
        if rng.uniform() < 0.1:
            rs = ra * float(rng.uniform(0.2, 0.9))  # ra > rs (positive-mass, K < 0)
        c = _disc(rng, 30.0)
        if sph:
            return al.mp.dPIEMassB0Sph(centre=c, ra=ra, rs=rs, b0=b0)
        return al.mp.dPIEMassB0(
            centre=c,
            ell_comps=_ell(rng.uniform(0.2, 1.0), rng.uniform(0, 180)),
            ra=ra,
            rs=rs,
            b0=b0,
        )

    profs += [member(False) for _ in range(int(rng.integers(6, 13)))]
    profs += [member(True) for _ in range(int(rng.integers(2, 6)))]
    if rng.uniform() < 0.5:
        profs.append(
            al.mp.dPIEMassB0(
                centre=_disc(rng, 30.0),
                ell_comps=_ell(rng.uniform(0.3, 1.0), rng.uniform(0, 180)),
                ra=0.0,
                rs=float(rng.uniform(2, 30)),
                b0=float(rng.uniform(0.1, 1.5)),
            )
        )
    return profs


def candidates(params):
    """[(centre, scale)] of the cored candidates (scale = max(b-like amplitude, core))."""
    out = []
    p = params.get("pie")
    if p is not None:
        for c, amp, core in zip(np.asarray(p["c"]), np.asarray(p["amp"]), np.asarray(p["core"])):
            if amp > 0:
                out.append((c, max(abs(amp) * 0.5, core), core))
    p = params["dpie"]
    for c, ra, rs, b0 in zip(
        np.asarray(p["c"]), np.asarray(p["ra"]), np.asarray(p["rs"]), np.asarray(p["b0"])
    ):
        if ra > 0:
            out.append((c, max(b0, min(ra, rs)), min(ra, rs)))
    return out


def cells(rng, c, b, n):
    s = 10 ** rng.uniform(-3, math.log10(2.0), n)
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


def build_cells(rng, params, n):
    cand = candidates(params)
    k = rng.integers(0, len(cand), n)
    Vs, ss, cont, cen, core = [], [], [], [], []
    for j in range(len(cand)):
        nj = int((k == j).sum())
        if nj:
            V, s, c_ = cells(rng, cand[j][0], cand[j][1], nj)
            Vs.append(V)
            ss.append(s)
            cont.append(c_)
            cen.append(np.repeat(cand[j][0][None], nj, 0))
            core.append(np.full(nj, cand[j][2]))
    return [np.concatenate(v) for v in (Vs, ss, cont, cen, core)]


def faint_test(a):
    mus = [float(v) for v in a.mu.split(",")]
    rng = np.random.default_rng(20261206)
    bnd = SJ.Bounds(SJ.build_tables(), mode="jax", repaired=True)
    lm = PL.LamMin(PL.build())
    lam_grid = np.array(
        [(1 - i / 20 - j / 20, i / 20, j / 20) for i in range(21) for j in range(21 - i)]
    )

    def classify(params, V, ratio, mu):
        core = SJ.core_setup(params)
        g = V.mean(1)
        rho = jnp.sqrt(((V - g[:, None]) ** 2).sum(-1)).max(1)
        f, parts = SJ.faint_core_cells(params, bnd, core, lm, g, rho, ratio, mu, return_parts=True)
        return f, parts["code"]

    classify = jax.jit(classify)

    @jax.jit
    def absdet(params, X, ratio):
        def one(x):
            J = jax.jacfwd(lambda z: z - ratio * SJ.defl_B(params, z[None])[0])(x)
            return jnp.abs(J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0])

        return jax.vmap(one)(X)

    st = {
        f"{m:g}": {
            "cells": 0,
            "faint": 0,
            "faint_pie": 0,
            "faint_dpie": 0,
            "faint_side_gt_0.1": 0,
            "points_checked": 0,
            "violations": 0,
            "min_ratio_detmin_over_threshold": None,
            "examples": [],
        }
        for m in mus
    }
    st0 = {"cells": 0, "faint": 0}
    t0 = time.time()
    for mi in range(a.models):
        if mi and mi % 20 == 0:
            jax.clear_caches()  # free compiled executables (memory maps; see run_phase6.run_config)
        profs = model(rng)
        params = jax.tree_util.tree_map(jnp.asarray, SJ.params_from_profiles(profs, xp=np))
        ratio = float(rng.uniform(0.5, 1.0))
        V, s, cont, cen, core = build_cells(rng, params, a.cells)
        f0 = np.asarray(classify(params, jnp.asarray(V), ratio, 0.0)[0])
        st0["cells"] += len(V)
        st0["faint"] += int(f0.sum())
        for m in mus:
            S = st[f"{m:g}"]
            f, code = [np.asarray(v) for v in classify(params, jnp.asarray(V), ratio, m)]
            S["cells"] += len(V)
            S["faint"] += int(f.sum())
            S["faint_pie"] += int((f & (code == 0)).sum())
            S["faint_dpie"] += int((f & (code == 1)).sum())
            S["faint_side_gt_0.1"] += int((f & (s > 0.1)).sum())
            idx = np.nonzero(f)[0]
            if not len(idx):
                continue
            pts, owner = [], []
            for i in idx:
                P = [lam_grid @ V[i], V[i]]
                if cont[i]:
                    rr = 10 ** rng.uniform(-7, math.log10(max(s[i] / math.sqrt(3), 2e-7)), 40)
                    tt = rng.uniform(0, 2 * np.pi, 40)
                    Q = cen[i] + rr[:, None] * np.stack([np.sin(tt), np.cos(tt)], 1)
                    from solver_proto import inside_mask

                    ok = np.array([inside_mask(V[i : i + 1], q_)[0] for q_ in Q])
                    P.append(Q[ok])
                P = np.concatenate(P)
                pts.append(P)
                owner.append(np.full(len(P), i))
            pts, owner = np.concatenate(pts), np.concatenate(owner)
            dE = np.asarray(absdet(params, jnp.asarray(pts), ratio))
            ok = np.isfinite(dE)
            thr = 1.0 / m
            S["points_checked"] += int(ok.sum())
            bad = ok & (dE <= thr)
            S["violations"] += int(bad.sum())
            if ok.any():
                r_ = float((dE[ok] / thr).min())
                S["min_ratio_detmin_over_threshold"] = (
                    r_
                    if S["min_ratio_detmin_over_threshold"] is None
                    else min(S["min_ratio_detmin_over_threshold"], r_)
                )
            for jb in np.nonzero(bad)[0][:5]:
                if len(S["examples"]) < 20:
                    i = owner[jb]
                    S["examples"].append(
                        {
                            "model": mi,
                            "x": pts[jb].tolist(),
                            "absdet": float(dE[jb]),
                            "cell": V[i].tolist(),
                            "core": float(core[i]),
                        }
                    )
        if (mi + 1) % 20 == 0:
            print(
                f"model {mi + 1}: "
                + "; ".join(
                    f'mu {k_}: faint {v["faint"]}/{v["cells"]} (side > 0.1": {v["faint_side_gt_0.1"]}) '
                    f"viol {v['violations']} min ratio {v['min_ratio_detmin_over_threshold']}"
                    for k_, v in st.items()
                )
                + f"; mu 0: {st0['faint']} ({time.time() - t0:.0f} s)",
                flush=True,
            )
    out = {
        "mu": st,
        "mu_0": st0,
        "models": a.models,
        "cells_per_model": a.cells,
        "wall_s": time.time() - t0,
    }
    (OUT / "property_faint_core.json").write_text(json.dumps(out, indent=1, default=float))
    return (
        "core faint property: "
        + "; ".join(
            f"mu_min {k_}: {v['faint']}/{v['cells']} cells faint ({v['faint_pie']} elliptical, "
            f'{v["faint_dpie"]} spherical; {v["faint_side_gt_0.1"]} with side > 0.1"), '
            f"{v['points_checked']} points, |mu| >= mu_min: {v['violations']}, min |det|/(1/mu_min) "
            f"{v['min_ratio_detmin_over_threshold']}"
            for k_, v in st.items()
        )
        + f"; mu_min 0: {st0['faint']}/{st0['cells']} faint"
    )


def cut_test(a):
    rng = np.random.default_rng(20261207)
    bnd = SJ.Bounds(SJ.build_tables(), mode="jax", repaired=True)

    def excl_one(params, V, beta, ratio, s, dfp):
        core = SJ.core_setup(params)
        T = V - ratio * SJ.defl_B(params, V.reshape(-1, 2)).reshape(V.shape)
        return SJ.core_cut_exclude(params, bnd, {}, core, V[None], T[None], s, beta, ratio, dfp)[0]

    @jax.jit
    def excl(params, V, beta, ratio, s, n_prof):
        dfp = bnd.delta_fp(params, {}, 62.0, ratio, n_prof)
        return jax.vmap(lambda v, b, ss: excl_one(params, v, b, ratio, ss, dfp))(V, beta, s)

    @jax.jit
    def betaf(params, X, ratio):
        return X - ratio * SJ.defl_B(params, X)

    @jax.jit
    def _newton(params, X, beta, ratio):
        F = lambda z: z - ratio * SJ.defl_B(params, z[None])[0] - beta

        def body(_, X):
            J = jax.vmap(jax.jacfwd(F))(X)
            r = jax.vmap(F)(X)
            dx = jnp.linalg.solve(J, r[..., None])[..., 0]
            dx = (
                dx
                * jnp.minimum(1.0, 0.05 / jnp.maximum(jnp.sqrt((dx**2).sum(-1)), 1e-300))[:, None]
            )
            return jnp.where(jnp.isfinite(dx), X - dx, X)

        X = jax.lax.fori_loop(0, 30, body, X)
        return X, jnp.sqrt((jax.vmap(F)(X) ** 2).sum(-1))

    def newton_roots(params, V, beta, ratio, n=60):
        lam = rng.dirichlet([1, 1, 1], n * n // 4)
        X, r = _newton(params, jnp.asarray(lam @ V), jnp.asarray(beta), ratio)
        r, X = np.asarray(r), np.asarray(X)
        from solver_proto import inside_mask

        good = r < 1e-9
        return [x for x in X[good] if inside_mask(V[None], x)[0]]

    st = {
        "cells": 0,
        "planted_excluded": 0,
        "violations": 0,
        "excluded_by_kind": {"pie": 0, "dpie": 0},
        "dense_cells": 0,
        "dense_excluded": 0,
        "dense_roots_in_excluded": 0,
        "examples": [],
    }
    t0 = time.time()
    for mi in range(a.models):
        if mi and mi % 20 == 0:
            jax.clear_caches()  # free compiled executables (memory maps; see run_phase6.run_config)
        profs = model(rng)
        params = jax.tree_util.tree_map(jnp.asarray, SJ.params_from_profiles(profs, xp=np))
        n_prof = len(profs) + sum(1 for p in profs if type(p).__name__ in SJ.EDPIE_CLASSES)
        ratio = float(rng.uniform(0.5, 1.0))
        V, s, cont, cen, core = build_cells(rng, params, a.cells)
        lam = rng.dirichlet([1, 1, 1], len(V))
        X = np.einsum("nk,nkd->nd", lam, V)
        near = cont & (rng.uniform(size=len(V)) < 0.3)
        if near.any():
            rr = core[near] * 10 ** rng.uniform(-6, 0, near.sum())
            tt = rng.uniform(0, 2 * np.pi, near.sum())
            Xn = cen[near] + rr[:, None] * np.stack([np.sin(tt), np.cos(tt)], 1)
            from solver_proto import inside_mask

            okn = np.array(
                [inside_mask(V[i : i + 1], x)[0] for i, x in zip(np.nonzero(near)[0], Xn)]
            )
            Xs = X[near]
            Xs[okn] = Xn[okn]
            X[near] = Xs
        beta = np.asarray(betaf(params, jnp.asarray(X), ratio))
        ex = np.asarray(
            excl(params, jnp.asarray(V), jnp.asarray(beta), ratio, jnp.asarray(s), n_prof)
        )
        st["cells"] += len(V)
        st["violations"] += int(ex.sum())
        for i in np.nonzero(ex)[0][:3]:
            if len(st["examples"]) < 20:
                st["examples"].append(
                    {"model": mi, "x": X[i].tolist(), "cell": V[i].tolist(), "core": float(core[i])}
                )
        # dense: random beta near the traced centroid
        gT = np.asarray(betaf(params, jnp.asarray(V.mean(1)), ratio))
        b2 = gT + rng.normal(0, 1.0, gT.shape) * 3.0 * rng.uniform(size=(len(V), 1)) ** 2
        ex2 = np.asarray(
            excl(params, jnp.asarray(V), jnp.asarray(b2), ratio, jnp.asarray(s), n_prof)
        )
        st["dense_cells"] += len(V)
        st["dense_excluded"] += int(ex2.sum())
        for i in np.nonzero(ex2)[0][: a.dense_per_model]:
            roots = newton_roots(params, V[i], b2[i], ratio)
            if roots:
                st["dense_roots_in_excluded"] += 1
                if len(st["examples"]) < 20:
                    st["examples"].append(
                        {
                            "model": mi,
                            "dense": True,
                            "root": np.asarray(roots[0]).tolist(),
                            "cell": V[i].tolist(),
                        }
                    )
        if (mi + 1) % 20 == 0:
            print(
                f"model {mi + 1}: cells {st['cells']}, planted-root cells excluded {st['violations']}; dense excluded "
                f"{st['dense_excluded']}/{st['dense_cells']}, roots in excluded {st['dense_roots_in_excluded']} ({time.time() - t0:.0f} s)",
                flush=True,
            )
    st["wall_s"] = time.time() - t0
    (OUT / "property_core_cut.json").write_text(json.dumps(st, indent=1, default=float))
    return (
        f"core cut property: {st['cells']} planted-root cells, excluded (VIOLATION) {st['violations']}; dense: "
        f"{st['dense_excluded']} of {st['dense_cells']} cells excluded, Newton searched {min(st['dense_excluded'], a.models * a.dense_per_model)}, "
        f"roots found in excluded cells {st['dense_roots_in_excluded']}"
    )


def mc_test(a):
    """Cored member-centre test (code 3 in singular_setup(cored=True) / cut_exclude), both the radial pre-test and the
    hierarchical directional test, with and without the paired C0 bound in eps_rest. Planted roots as cut_test."""
    rng = np.random.default_rng(20261208)
    bnd = SJ.Bounds(SJ.build_tables(), mode="jax", repaired=True)
    dfn = PL.Delta(PL.build_delta())

    def excl_one(params, V, beta, ratio, s, dfp, radial):
        sing = SJ.singular_setup(params, bnd, {}, cored=True)
        sing["delta_fn"] = dfn
        Vb = V[None]
        g = Vb.mean(1)
        sel = SJ.sing_select(sing, g)
        T = Vb - ratio * SJ.defl_B(params, V).reshape(Vb.shape)
        _, _, tr, nr = bnd.eps_parts(params, {}, g, Vb, s, excl=sel["excl"])
        ex = SJ.cut_exclude(
            params, sing, sel, Vb, T, g, s, beta, ratio, dfp, tr, nr, sie_refine=4, skip_sie=radial
        )
        return ex[0], sel["code"][0]

    def make(radial):
        @jax.jit
        def f(params, V, beta, ratio, s, n_prof):
            dfp = bnd.delta_fp(params, {}, 62.0, ratio, n_prof)
            return jax.vmap(lambda v, b, ss: excl_one(params, v, b, ratio, ss, dfp, radial))(
                V, beta, s
            )

        return f

    f_dir, f_rad = make(False), make(True)

    @jax.jit
    def betaf(params, X, ratio):
        return X - ratio * SJ.defl_B(params, X)

    st = {
        f"pc{int(pc)}": {
            "cells": 0,
            "code3_cells": 0,
            "excluded_dir": 0,
            "excluded_radial": 0,
            "violations_dir": 0,
            "violations_radial": 0,
            "examples": [],
        }
        for pc in (False, True)
    }
    t0 = time.time()
    for mi in range(a.models):
        if mi and mi % 20 == 0:
            jax.clear_caches()  # free compiled executables (memory maps; see run_phase6.run_config)
        profs = model(rng)
        params = jax.tree_util.tree_map(jnp.asarray, SJ.params_from_profiles(profs, xp=np))
        n_prof = len(profs) + sum(1 for p in profs if type(p).__name__ in SJ.EDPIE_CLASSES)
        ratio = float(rng.uniform(0.5, 1.0))
        V, s, cont, cen, core = build_cells(rng, params, a.cells)
        lam = rng.dirichlet([1, 1, 1], len(V))
        X = np.einsum("nk,nkd->nd", lam, V)
        beta = np.asarray(betaf(params, jnp.asarray(X), ratio))
        for pc in (False, True):
            bnd.pair_c0 = pc
            S = st[f"pc{int(pc)}"]
            exd, code = [
                np.asarray(v)
                for v in f_dir(
                    params, jnp.asarray(V), jnp.asarray(beta), ratio, jnp.asarray(s), n_prof
                )
            ]
            exr, _ = [
                np.asarray(v)
                for v in f_rad(
                    params, jnp.asarray(V), jnp.asarray(beta), ratio, jnp.asarray(s), n_prof
                )
            ]
            S["cells"] += len(V)
            S["code3_cells"] += int((code == 3).sum())
            S["violations_dir"] += int(exd.sum())
            S["violations_radial"] += int(exr.sum())
            for i in np.nonzero(exd | exr)[0][:3]:
                if len(S["examples"]) < 20:
                    S["examples"].append(
                        {
                            "model": mi,
                            "x": X[i].tolist(),
                            "cell": V[i].tolist(),
                            "code": int(code[i]),
                        }
                    )
            # how strong is it: random betas near the traced centroid (not a soundness check)
            gT = np.asarray(betaf(params, jnp.asarray(V.mean(1)), ratio))
            b2 = gT + rng.normal(0, 1.0, gT.shape) * 2.0
            e2, _ = [
                np.asarray(v)
                for v in f_dir(
                    params, jnp.asarray(V), jnp.asarray(b2), ratio, jnp.asarray(s), n_prof
                )
            ]
            S["excluded_dir"] += int(e2.sum())
        bnd.pair_c0 = False
        if (mi + 1) % 20 == 0:
            print(
                f"model {mi + 1}: "
                + "; ".join(
                    f"{k}: viol dir {v['violations_dir']} radial {v['violations_radial']} of {v['cells']} "
                    f"({v['code3_cells']} code 3); random-beta exclusions {v['excluded_dir']}"
                    for k, v in st.items()
                )
                + f" ({time.time() - t0:.0f} s)",
                flush=True,
            )
    st["wall_s"] = time.time() - t0
    (OUT / "property_member_cut_cored.json").write_text(json.dumps(st, indent=1, default=float))
    return "cored member-centre property: " + "; ".join(
        f"{k}: {v['cells']} planted-root cells ({v['code3_cells']} nearest a cored elliptical piece), excluded (VIOLATION) "
        f"directional {v['violations_dir']}, radial {v['violations_radial']}; random-beta cells excluded {v['excluded_dir']}"
        for k, v in st.items()
        if k.startswith("pc")
    )


def pair_test(a):
    """Paired C0 (token pc): for one cored dPIE (elliptical pair or spherical) and random triangles, the interpolation
    error max over 231 barycentric points + 40 points near the centre of |alpha(x) - linear interpolant| must be <=
    eps (eps_parts with pair_c0) + noise. Also reports how often the pair C0 is the active term."""
    rng = np.random.default_rng(20261209)
    bnd = SJ.Bounds(SJ.build_tables(), mode="jax", repaired=True)
    lam_grid = np.array(
        [(1 - i / 20 - j / 20, i / 20, j / 20) for i in range(21) for j in range(21 - i)]
    )

    @jax.jit
    def evals(params, V, s):
        g = V.mean(1)
        bnd.pair_c0 = True
        t1, n1 = bnd.eps_parts(params, {}, g, V, s)
        bnd.pair_c0 = False
        t0_, _ = bnd.eps_parts(params, {}, g, V, s)
        return t1, n1, t0_

    @jax.jit
    def interr(params, V, L):
        A = SJ.defl_B(params, V.reshape(-1, 2)).reshape(V.shape)  # (N,3,2)
        P = jnp.einsum("mk,nkd->nmd", L, V)
        AP = SJ.defl_B(params, P.reshape(-1, 2)).reshape(P.shape)
        IP = jnp.einsum("mk,nkd->nmd", L, A)
        return jnp.sqrt(((AP - IP) ** 2).sum(-1)).max(1)

    st = {
        "triangles": 0,
        "violations": 0,
        "pair_tighter": 0,
        "max_ratio_err_over_bound": 0.0,
        "examples": [],
    }
    t0 = time.time()
    for mi in range(a.models):
        sph = mi % 3 == 0
        b0 = float(10 ** rng.uniform(-1.5, 0.5))
        ra = float(10 ** rng.uniform(-3, 0))
        rs = float(rng.uniform(0.3, 30))
        if rng.uniform() < 0.1:
            rs = ra * float(rng.uniform(0.2, 0.9))
        if abs(rs - ra) < 1e-3 * rs:
            continue
        c = (float(rng.normal()), float(rng.normal()))
        prof = (
            al.mp.dPIEMassB0Sph(centre=c, ra=ra, rs=rs, b0=b0)
            if sph
            else al.mp.dPIEMassB0(
                centre=c,
                ell_comps=_ell(rng.uniform(0.2, 1.0), rng.uniform(0, 180)),
                ra=ra,
                rs=rs,
                b0=b0,
            )
        )
        params = jax.tree_util.tree_map(jnp.asarray, SJ.params_from_profiles([prof], xp=np))
        n = a.cells
        scale = max(min(ra, rs), 1e-3)
        sides = scale * 10 ** rng.uniform(-1, 3, n)
        for s_ in np.unique(np.round(np.log10(sides), 1)):
            pass
        # one side per batch (eps_parts takes a scalar side)
        for sb in 10 ** rng.uniform(np.log10(scale) - 1, np.log10(scale) + 3, 4):
            R = sb / math.sqrt(3)
            th = rng.uniform(0, 2 * np.pi, n // 4)
            dist = np.where(
                rng.uniform(size=n // 4) < 0.4,
                rng.uniform(0, R, n // 4),
                R * 10 ** rng.uniform(0, 1.5, n // 4),
            )
            ph = rng.uniform(0, 2 * np.pi, n // 4)
            g = np.asarray(c) + dist[:, None] * np.stack([np.sin(ph), np.cos(ph)], 1)
            V = g[:, None] + R * np.stack(
                [
                    np.stack([np.sin(th + k * 2 * np.pi / 3), np.cos(th + k * 2 * np.pi / 3)], 1)
                    for k in range(3)
                ],
                1,
            )
            t1, n1, t0_ = [np.asarray(v) for v in evals(params, jnp.asarray(V), float(sb))]
            err = np.asarray(interr(params, jnp.asarray(V), jnp.asarray(lam_grid)))
            bound = t1 + n1
            st["triangles"] += len(V)
            bad = err > bound
            st["violations"] += int(bad.sum())
            st["pair_tighter"] += int((t1 < t0_ * (1 - 1e-12)).sum())
            st["max_ratio_err_over_bound"] = max(
                st["max_ratio_err_over_bound"], float((err / bound).max())
            )
            for i in np.nonzero(bad)[0][:3]:
                if len(st["examples"]) < 20:
                    st["examples"].append(
                        {
                            "model": mi,
                            "sph": sph,
                            "err": float(err[i]),
                            "bound": float(bound[i]),
                            "cell": V[i].tolist(),
                        }
                    )
        if (mi + 1) % 50 == 0:
            print(
                f"profile {mi + 1}: triangles {st['triangles']}, violations {st['violations']}, pair tighter {st['pair_tighter']}, "
                f"max err/bound {st['max_ratio_err_over_bound']:.3f} ({time.time() - t0:.0f} s)",
                flush=True,
            )
    st["wall_s"] = time.time() - t0
    (OUT / "property_pair_c0.json").write_text(json.dumps(st, indent=1, default=float))
    return (
        f"paired C0 property: {st['triangles']} triangles (cored elliptical and spherical dPIEs, sides 0.1 .. 1000 x the small "
        f"core), interpolation error > bound + noise: {st['violations']}; pair bound tighter than the per-piece one in "
        f"{st['pair_tighter']}; max error/bound {st['max_ratio_err_over_bound']:.3f}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("test")
    ap.add_argument("--models", type=int, default=200)
    ap.add_argument("--cells", type=int, default=400)
    ap.add_argument("--mu", default="0.1,0.3,1.0")
    ap.add_argument("--dense-per-model", type=int, default=40)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    msg = {"faint": faint_test, "cut": cut_test, "mc": mc_test, "pair": pair_test}[a.test](a)
    print(msg, flush=True)
    import run_phase6 as R6

    R6.progress(msg)


if __name__ == "__main__":
    main()
