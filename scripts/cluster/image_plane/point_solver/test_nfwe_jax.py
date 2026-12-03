"""Phase 8 (2026-12-02): JAX property tests of the wired elliptical NFW family "nfwe" in solver_certified_jax.

usage: python test_nfwe_jax.py [--models 60] [--cells 600]

A. JAX bounds = NumPy bounds: Bounds.eps_parts of a one-NFW model (bound part) vs nfw_elliptical_bounds'
   NumPy NfwePieceBound.eps on the same cells; Bounds.M_ball vs NfwePieceBound.M_env; the input-rounding terms compared.
B. Keep rule never discards a cell holding a planted root: random lenses = an elliptical NFW halo (q 0.2 .. 1,
   kappa_s 0.05 .. 0.6, r_s 5 .. 150") + an elliptical cored dPIE BCG + 2 zero-core spherical dPIE members + 2 elliptical
   cored dPIE members + 1 SIS + shear, distance ratio U(0.5, 1). Cells (equilateral, random orientation, side log-U(1e-6,
   1) r_s, capped at 20") of kinds: holding the NFW centre (a fifth with the centre exactly on a vertex), holding a focus
   (a fifth with the focus on a vertex), near a member, anywhere. Planted root x: uniform in the cell, or (for a third
   of the centre / focus cells) at 1e-12 .. 1e-2 r_s from the centre / focus inside the cell; beta = beta(x) with the
   solver's own deflection. Keep rule exactly as the solver's step 0: keep iff not finite or tri_distance(T, beta) <=
   ratio (sum_p (eps_p + noise_p)) + delta_fp. Excluding a planted-root cell is a VIOLATION.
C. Singular-centre cut test (cut_exclude) with the NFW in the "rest": cells round the zero-core members holding a planted
   root; excluded = VIOLATION.
D. domain_ok refuses q < 0.2, q > 1, kappa_s <= 0, r_s <= 0, non-finite values; accepts the valid range; and a whole
   solve of a model with q = 0.15 returns refused.
Writes results/phase8/nfwe_jax_property.json.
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
import cases as cs
import solver_certified_jax as SJ
import nfw_elliptical as NE
import nfw_elliptical_bounds as NB

OUT = cs.RESULTS / "phase8" / "nfwe_jax_property.json"


def ell(q, ang):
    f = (1 - q) / (1 + q)
    return (f * math.sin(2 * math.radians(ang)), f * math.cos(2 * math.radians(ang)))


def random_model(rng):
    q = (
        float(rng.uniform(0.2, 1.0))
        if rng.uniform() > 0.1
        else float(rng.choice([1.0, 0.2, 0.999]))
    )
    rs = float(10 ** rng.uniform(math.log10(5), math.log10(150)))
    nfw = al.mp.NFW(
        centre=tuple(rng.uniform(-3, 3, 2)),
        ell_comps=ell(q, rng.uniform(0, 180)),
        kappa_s=float(rng.uniform(0.05, 0.6)),
        scale_radius=rs,
    )
    profs = [
        nfw,
        al.mp.dPIEMassB0(
            centre=tuple(np.asarray(nfw.centre) + rng.uniform(-1, 1, 2)),
            ell_comps=ell(rng.uniform(0.4, 0.95), rng.uniform(0, 180)),
            ra=float(rng.uniform(0.1, 1.0)),
            rs=float(rng.uniform(20, 80)),
            b0=float(rng.uniform(1, 4)),
        ),
    ]
    for _ in range(2):
        b0 = float(rng.uniform(0.05, 1.0))
        profs.append(
            al.mp.dPIEMassB0Sph(
                centre=tuple(rng.uniform(-25, 25, 2)), ra=0.0, rs=max(5.0, 10 * b0), b0=b0
            )
        )
    for _ in range(2):
        b0 = float(rng.uniform(0.1, 1.0))
        profs.append(
            al.mp.dPIEMassB0(
                centre=tuple(rng.uniform(-25, 25, 2)),
                ell_comps=ell(rng.uniform(0.5, 1), rng.uniform(0, 180)),
                ra=0.03,
                rs=max(3.0, 10 * b0),
                b0=b0,
            )
        )
    profs.append(
        al.mp.IsothermalSph(
            centre=tuple(rng.uniform(-25, 25, 2)), einstein_radius=float(rng.uniform(0.05, 0.8))
        )
    )
    profs.append(
        al.mp.ExternalShear(
            gamma_1=float(rng.uniform(-0.08, 0.08)), gamma_2=float(rng.uniform(-0.08, 0.08))
        )
    )
    return profs


def tri(rng, s):
    th = rng.uniform(0, 2 * np.pi)
    return (
        np.array([[math.sin(th + a), math.cos(th + a)] for a in (0, 2 * np.pi / 3, 4 * np.pi / 3)])
        * s
        / math.sqrt(3)
    )


def cells_holding(rng, pt, rs, n, cap=20.0):
    """n equilateral cells holding the point pt (a fifth with pt exactly on a vertex)."""
    V = np.zeros((n, 3, 2))
    for i in range(n):
        s = min(rs * 10 ** rng.uniform(-6, 0), cap)
        T = tri(rng, s)
        if rng.uniform() < 0.2:
            V[i] = pt - T[rng.integers(3)] + T
        else:
            V[i] = pt - rng.dirichlet((1, 1, 1)) @ T + T
    return V


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=int, default=60)
    ap.add_argument("--cells", type=int, default=600)
    a = ap.parse_args()
    rng = np.random.default_rng(20261208)
    tables = SJ.build_tables()
    bnd = SJ.Bounds(tables, mode="jax", repaired=True)
    t0 = time.time()
    st = {
        "A_bounds": {
            "cells": 0,
            "eps_rel_max": 0.0,
            "eps_mismatch_1e-12": 0,
            "Mball_rel_max": 0.0,
            "Mball_mismatch_1e-12": 0,
            "input_noise_jax_over_np_min": np.inf,
            "input_noise_jax_over_np_max": 0.0,
        },
        "B_keep": {"cells": 0, "violations": 0, "by_kind": {}, "examples": []},
        "C_cut": {"cells": 0, "excluded_cells_with_root": 0, "cut_candidates": 0, "examples": []},
        "D_domain": {},
    }

    @jax.jit
    def keep_rule(params, V, beta, ratio):
        g = V.mean(1)
        s = jnp.sqrt(((V[:, 0] - V[:, 1]) ** 2).sum(-1))
        tot, nz = jax.vmap(
            lambda gi, Vi, si: tuple(
                v[0] for v in bnd.eps_parts(params, {}, gi[None], Vi[None], si)
            )
        )(g, V, s)
        T = V - ratio * SJ.defl_B(params, V.reshape(-1, 2)).reshape(V.shape)
        dfp = bnd.delta_fp(params, {}, 62.0, ratio, 9)
        eps = ratio * (tot + nz) + dfp
        d = jax.vmap(lambda Ti, b: SJ.tri_distance(Ti[None], b)[0])(T, beta)
        fin = jnp.all(jnp.isfinite(T.reshape(T.shape[0], -1)), 1)
        return (~fin) | ~(d > eps), d, eps

    @jax.jit
    def cut_rule(params, V, beta, ratio):
        sing = SJ.singular_setup(params, bnd, {})
        g = V.mean(1)
        sel = SJ.sing_select(sing, g)
        s = jnp.sqrt(((V[:, 0] - V[:, 1]) ** 2).sum(-1))
        T = V - ratio * SJ.defl_B(params, V.reshape(-1, 2)).reshape(V.shape)

        def parts(gi, Vi, si, exi):
            r = bnd.eps_parts(
                params, {}, gi[None], Vi[None], si, excl={k: v[None] for k, v in exi.items()}
            )
            return tuple(v[0] for v in r)

        tot, nz, tr, nr = jax.vmap(parts)(g, V, s, sel["excl"])
        dfp = bnd.delta_fp(params, {}, 62.0, ratio, 9)

        def one(Vi, Ti, gi, si, b, tri_, nri, sl):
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
                tri_[None],
                nri[None],
            )[0]

        return jax.vmap(one)(V, T, g, s, beta, tr, nr, sel)

    @jax.jit
    def beta_of(params, X, ratio):
        return X - ratio * SJ.defl_B(params, X)

    for m in range(a.models):
        if m and m % 12 == 0:
            jax.clear_caches()
        profs = random_model(rng)
        params = jax.tree_util.tree_map(jnp.asarray, SJ.params_from_profiles(profs, xp=np))
        ratio = float(rng.uniform(0.5, 1.0))
        pc = NE.params_of(profs[0])
        c = np.array(pc["c"])
        rs = pc["rs"]
        q = pc["q"]
        e = math.sqrt((1 - q) * (1 + q))
        ph = math.radians(pc["phi"])
        foci = (
            [c + sgn * e * rs * np.array([math.sin(ph), math.cos(ph)]) for sgn in (1, -1)]
            if e > 0
            else [c]
        )
        members = [np.asarray(p.centre, float) for p in profs[2:7]]
        # ---------------- A: one-NFW model bounds, JAX vs NumPy
        p1 = jax.tree_util.tree_map(jnp.asarray, SJ.params_from_profiles([profs[0]], xp=np))
        n = 200
        s_all = rs * 10 ** rng.uniform(-6, 0.5, n)
        G = c + (rs * 10 ** rng.uniform(-8, 1.5, n))[:, None] * np.stack(
            [np.sin(t := rng.uniform(0, 2 * np.pi, n)), np.cos(t)], 1
        )
        pb = NB.make_piece_bound(pc)
        for k in range(n):
            s = float(s_all[k])
            V = (G[k] + tri(rng, s))[None]
            tot, nz = bnd.eps_parts(p1, {}, jnp.asarray(V.mean(1)), jnp.asarray(V), s)
            R = s / math.sqrt(3)
            dist = float(np.hypot(*(V.mean(1)[0] - c)))
            d, D = max(dist - R, 0.0), dist + R
            enp = float(pb.eps(np.array([d]), np.array([D]), R, s)[0])
            ej = float(tot[0])
            rel = abs(ej - enp) / max(abs(enp), 1e-300)
            st["A_bounds"]["eps_rel_max"] = max(st["A_bounds"]["eps_rel_max"], rel)
            st["A_bounds"]["eps_mismatch_1e-12"] += int(rel > 1e-12)
            rho = R
            Mj = float(bnd.M_ball(p1, jnp.asarray(V.mean(1)), jnp.asarray([rho]))[0])
            Mn = float(pb.M_env(np.array([max(dist - rho, 0.0)]))[0])
            if np.isfinite(Mn) or np.isfinite(Mj):
                relm = (
                    abs(Mj - Mn) / max(abs(Mn), 1e-300)
                    if (np.isfinite(Mj) and np.isfinite(Mn))
                    else np.inf
                )
                st["A_bounds"]["Mball_rel_max"] = max(st["A_bounds"]["Mball_rel_max"], relm)
                st["A_bounds"]["Mball_mismatch_1e-12"] += int(relm > 1e-12)
            nzj = float(nz[0])
            nzn = float(pb.noise(np.array([d]))[0])
            r_ = nzj / nzn
            st["A_bounds"]["input_noise_jax_over_np_min"] = min(
                st["A_bounds"]["input_noise_jax_over_np_min"], r_
            )
            st["A_bounds"]["input_noise_jax_over_np_max"] = max(
                st["A_bounds"]["input_noise_jax_over_np_max"], r_
            )
            st["A_bounds"]["cells"] += 1
        # ---------------- B: keep rule with planted roots
        kinds = rng.choice(4, a.cells, p=[0.35, 0.3, 0.15, 0.2])
        Vs, X, K = [], [], []
        for kk in range(4):
            nk = int((kinds == kk).sum())
            if not nk:
                continue
            if kk == 0:
                V = cells_holding(rng, c, rs, nk)
                anchor = c
                name = "centre"
            elif kk == 1:
                f = foci[rng.integers(len(foci))]
                V = cells_holding(rng, f, rs, nk)
                anchor = f
                name = "focus" if e > 0 else "centre"
            elif kk == 2:
                mc = members[rng.integers(len(members))]
                V = cells_holding(rng, mc + rng.normal(0, 0.3, 2), 2.0, nk, cap=2.0)
                anchor = None
                name = "member"
            else:
                V = cells_holding(rng, c + rng.uniform(-30, 30, 2), rs, nk)
                anchor = None
                name = "random"
            x = np.einsum("nk,nkd->nd", rng.dirichlet((1, 1, 1), nk), V)
            if anchor is not None:
                from solver_proto import inside_mask

                for i in range(nk):
                    if rng.uniform() < 1 / 3:
                        tt = rng.uniform(0, 2 * np.pi)
                        xn = anchor + rs * 10 ** rng.uniform(-12, -2) * np.array(
                            [math.sin(tt), math.cos(tt)]
                        )
                        if inside_mask(V[i : i + 1], xn)[0]:
                            x[i] = xn
            Vs.append(V)
            X.append(x)
            K += [name] * nk
        V = np.concatenate(Vs)
        x = np.concatenate(X)
        beta = np.asarray(beta_of(params, jnp.asarray(x), ratio))
        keep, dist, eps = (
            np.asarray(v) for v in keep_rule(params, jnp.asarray(V), jnp.asarray(beta), ratio)
        )
        for i in range(len(V)):
            kd = st["B_keep"]["by_kind"].setdefault(
                K[i], {"cells": 0, "violations": 0, "dist_over_eps_max": 0.0}
            )
            kd["cells"] += 1
            kd["dist_over_eps_max"] = max(kd["dist_over_eps_max"], float(dist[i] / eps[i]))
            if not keep[i]:
                kd["violations"] += 1
                st["B_keep"]["violations"] += 1
                if len(st["B_keep"]["examples"]) < 10:
                    st["B_keep"]["examples"].append(
                        {
                            "model": m,
                            "kind": K[i],
                            "V": V[i].tolist(),
                            "x": x[i].tolist(),
                            "dist": float(dist[i]),
                            "eps": float(eps[i]),
                        }
                    )
        st["B_keep"]["cells"] += len(V)
        # ---------------- C: cut test round the zero-core members with the NFW in the rest
        zc = [np.asarray(p.centre, float) for p in profs[2:4]] + [
            np.asarray(profs[6].centre, float)
        ]
        Vc = np.concatenate(
            [cells_holding(rng, z + rng.normal(0, 0.05, 2), 0.5, a.cells // 6, cap=0.5) for z in zc]
        )
        xc = np.einsum("nk,nkd->nd", rng.dirichlet((1, 1, 1), len(Vc)), Vc)
        bc = np.asarray(beta_of(params, jnp.asarray(xc), ratio))
        ex = np.asarray(cut_rule(params, jnp.asarray(Vc), jnp.asarray(bc), ratio))
        st["C_cut"]["cells"] += len(Vc)
        st["C_cut"]["excluded_cells_with_root"] += int(ex.sum())
        if ex.any() and len(st["C_cut"]["examples"]) < 10:
            i = int(np.nonzero(ex)[0][0])
            st["C_cut"]["examples"].append({"model": m, "V": Vc[i].tolist(), "x": xc[i].tolist()})
        if m % 10 == 0:
            print(
                f"model {m}: A {st['A_bounds']['eps_mismatch_1e-12']} mismatches, B {st['B_keep']['violations']} violations of "
                f"{st['B_keep']['cells']}, C {st['C_cut']['excluded_cells_with_root']} of {st['C_cut']['cells']} ({time.time() - t0:.0f} s)",
                flush=True,
            )
    # ---------------- D: domain_ok
    base = SJ.params_from_profiles(
        [al.mp.NFW(centre=(0.0, 0.0), ell_comps=ell(0.5, 30.0), kappa_s=0.2, scale_radius=20.0)],
        xp=np,
    )
    cases_ = {
        "valid q 0.5": {},
        "q 0.2": {"q": 0.2},
        "q 1": {"q": 1.0},
        "q 0.19": {"q": 0.19},
        "q 1.01": {"q": 1.01},
        "q nan": {"q": np.nan},
        "ks 0": {"ks": 0.0},
        "ks -0.1": {"ks": -0.1},
        "rs 0": {"rs": 0.0},
        "rs inf": {"rs": np.inf},
        "c nan": {"c": np.array([[np.nan, 0.0]])},
        "phi nan": {"phi": np.nan},
    }
    for name, mod in cases_.items():
        pp = {f: dict(v) for f, v in base.items()}
        for k_, v_ in mod.items():
            pp["nfwe"][k_] = np.asarray(v_, float) if k_ == "c" else np.array([v_], float)
        st["D_domain"][name] = bool(SJ.domain_ok(jax.tree_util.tree_map(jnp.asarray, pp)))
    # a full solve with q = 0.15 (library NFW, eps = (1 - q)/(1 + q))
    tr = al.Tracer(
        galaxies=[
            al.Galaxy(
                redshift=0.5,
                mass=al.mp.NFW(
                    centre=(0.0, 0.0), ell_comps=ell(0.15, 10.0), kappa_s=0.3, scale_radius=10.0
                ),
            ),
            al.Galaxy(redshift=1.0),
        ]
    )
    import lensmap
    import run_certified_jax as rcj

    lm = lensmap.LensMap(tr, 1.0, name="q015")
    cj = SJ.CertifiedJax(
        {"origin": (0.0, 0.0), "size": 10.0}, 0.2, s_stop=0.01, K=128, backend="B", tables=tables
    )
    model, info = cj.model_from_lensmap(lm)
    out = cj.solve(
        model,
        {"beta": jnp.asarray([[0.01, 0.02]]), "ratio": jnp.asarray([rcj.ratio_of(lm)[0]])},
        info,
    )
    st["D_domain"]["solve q 0.15 refused"] = bool(np.asarray(out["refused"])[0])
    cjA = SJ.CertifiedJax(
        {"origin": (0.0, 0.0), "size": 10.0}, 0.2, s_stop=0.01, K=128, backend="A", tables=tables
    )
    st["D_domain"]["backend A refuses (static)"] = cjA.model_from_lensmap(lm)[0] is None
    st["seconds"] = time.time() - t0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(st, indent=1, default=float))
    print(json.dumps(st, indent=1, default=float))


if __name__ == "__main__":
    main()
