"""Phase 5 (2026-11-30): tests of the two review fixes (review/review_jax_phase4.md findings 1, 2, 9).

usage: python test_review_fixes.py edge|band|domain|property|centre [options]

edge      planted images at points of the field box that the OLD (phase-4) step-0 lattice leaves uncovered (as
          review/scripts/phase4/field_edge_gap.py: SIE + shear on the 7" field, cored dPIE host + shear on the 100" field),
          solved with the fixed solver (default) and with the old-lattice option (token ol) for contrast.
band      1,000 planted images in the outer 1" band of EACH of the 4 edges, per field (same two lenses plus the Pandora
          model on the 120" field): theta uniform in the band, beta = beta(theta); |mu| > 0.1 images must be returned or flagged.
domain    review/scripts/phase4/param_domain.py extended: dPIE ra > rs, ra == rs, negative b / b0 / kappa_s, a negative
          elliptical-dPIE strength; per variant: images (brute-force Newton truth), lost, SILENT, refused.
property  bound property test with amplitudes and (ra, rs) drawn across the real line: for every random triangle,
          "domain_ok is False (refused), or eps_p >= true interpolation error".
centre    finding 9: beta = c - r alpha_rest(c) for a zero-core centre c (x = c solves the implemented map); is c returned
          unflagged? (fixed solver and old option)
Writes results/review_fixes_<test>.json and appends to results/_progress_elliptical.md.
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import argparse
import json
import math
import sys
import time

import numpy as np

import solver_certified_jax as SJ
import run_certified_jax as rcj
import jax
import jax.numpy as jnp

import autolens as al
import cases as cs
import run_elliptical as R

CFG5 = R.P5
CFG_OLD = R.P4_OLD


def solver(field_, scale, cfg=CFG5):
    K, s_stop, opts = rcj.parse_config(cfg)
    return SJ.CertifiedJax(
        field_, scale, s_stop=s_stop, K=K, backend="B", tables=SJ.build_tables(), **opts
    )


def params_of(profiles):
    return jax.tree_util.tree_map(jnp.asarray, SJ.params_from_profiles(profiles, xp=np))


def solve(cj, profiles, betas, ratios, params=None):
    model = {"params": params_of(profiles) if params is None else params, "bdata": {}}
    info = {
        "n_profiles": len(profiles) + sum(type(p).__name__ in SJ.EDPIE_CLASSES for p in profiles)
    }
    src = {
        "beta": jnp.asarray(np.asarray(betas, float).reshape(-1, 2)),
        "ratio": jnp.asarray(np.asarray(ratios, float).reshape(-1)),
    }
    return jax.tree_util.tree_map(np.asarray, cj.solve(model, src, info))


def flagged(out, j):
    return (
        bool(out["overflow"][j])
        or int(out["n_unresolved"][j]) > 0
        or bool(out.get("refused", np.zeros(len(out["overflow"]), bool))[j])
    )


def images(out, j):
    return out["images"][j][out["image_valid"][j]]


@jax.jit
def beta_det(params, X, rr):
    def one(x, r):
        f = lambda z: z - r * SJ.defl_B(params, z[None])[0]
        J = jax.jacfwd(f)(x)
        return f(x), J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]

    return jax.vmap(one)(X, rr)


def plant(cj, profs, thetas, ratio=1.0, chunk=64):
    """Solve beta = beta(theta) for every theta; returns per-image dicts (mu, returned?, flagged?)."""
    params = params_of(profs)
    th = np.asarray(thetas, float)
    rr = np.full(len(th), ratio)
    b, det = [np.asarray(v) for v in beta_det(params, jnp.asarray(th), jnp.asarray(rr))]
    mu = 1.0 / det
    rows = []
    for i in range(0, len(th), chunk):
        sl = slice(i, i + chunk)
        n = len(th[sl])
        pad = chunk - n
        bb = np.concatenate([b[sl], np.repeat(b[sl][:1], pad, 0)]) if pad else b[sl]
        out = solve(cj, profs, bb, np.full(chunk, ratio))
        for j in range(n):
            im = images(out, j)
            d = np.hypot(*(im - th[i + j]).T).min() if len(im) else np.inf
            rows.append(
                {
                    "theta": th[i + j].tolist(),
                    "mu": float(mu[i + j]),
                    "found": bool(d <= 0.01),
                    "flagged": flagged(out, j),
                    "refused": bool(out["refused"][j]),
                    "overflow": bool(out["overflow"][j]),
                    "unresolved": int(out["n_unresolved"][j]),
                }
            )
    return rows


def tally(rows, field_):
    o, h = np.asarray(field_["origin"], float), 0.5 * field_["size"]
    br = [
        r
        for r in rows
        if np.isfinite(r["mu"])
        and abs(r["mu"]) > 0.1
        and np.abs(np.asarray(r["theta"]) - o).max() <= h
    ]
    lost = [r for r in br if not r["found"]]
    return {
        "planted": len(rows),
        "bright_in_field": len(br),
        "lost": len(lost),
        "silent": sum(not r["flagged"] for r in lost),
        "flagged_problems": sum(r["flagged"] for r in rows),
        "examples_silent": [r for r in lost if not r["flagged"]][:5],
    }


GAL = (
    {"origin": [0.0, 0.0], "size": 7.0},
    0.4,
    [
        al.mp.Isothermal(centre=(0.05, -0.1), einstein_radius=1.6, ell_comps=(0.1, -0.05)),
        al.mp.ExternalShear(gamma_1=0.03, gamma_2=-0.02),
    ],
)
CLU = (
    {"origin": [0.0, 0.0], "size": 100.0},
    2.0,
    [
        al.mp.dPIEMassB0Sph(centre=(0.3, -0.2), ra=3.0, rs=150.0, b0=20.0),
        al.mp.ExternalShear(gamma_1=0.05, gamma_2=0.02),
    ],
)


def test_edge(log):
    rng = np.random.default_rng(7)
    out = {}
    for name, (fld, scale, profs) in (("galaxy", GAL), ("cluster", CLU)):
        _, _, Vold, _ = SJ.lattice(fld, scale, pad=False)
        h = fld["size"] / 2
        P = np.stack(
            [
                rng.uniform(h - 0.3 * scale, h, 20000) * rng.choice([-1, 1], 20000),
                rng.uniform(-0.95 * h, 0.95 * h, 20000),
            ],
            1,
        )
        U = P[~SJ.in_any_triangle(Vold, P)][:48]
        for tag, cfg in (("fixed", CFG5), ("old_lattice", CFG_OLD)):
            cj = solver(fld, scale, cfg)
            t = tally(plant(cj, profs, U), fld)
            out[f"{name}/{tag}"] = t
            log(
                f"edge {name} {tag}: {t['planted']} planted at old-lattice gaps, |mu|>0.1 {t['bright_in_field']}, lost {t['lost']}, "
                f"SILENT {t['silent']}"
            )
    return out


def test_band(log, n=1000):
    rng = np.random.default_rng(8)
    out = {}
    sets = [("galaxy", GAL), ("cluster", CLU)]
    try:
        tracer, fams = cs.pandora_tracer_and_families()
        import bounds as B
        from lensmap import LensMap

        lm = LensMap(tracer, fams[0]["redshift"])
        profs = [p for p, _ in B.mass_profiles(lm)]
        ratio = rcj.ratio_of(lm)[0]
        sets.append(("pandora", (cs.PANDORA_FIELD, 2.0, profs)))
    except Exception as exc:  # pragma: no cover
        log(f"band: Pandora model not built ({exc})")
        ratio = 1.0
    for name, (fld, scale, profs) in sets:
        cj = solver(fld, scale)
        o, h = np.asarray(fld["origin"], float), fld["size"] / 2
        th = []
        for edge in range(4):
            u = rng.uniform(-h, h, n)
            dpt = rng.uniform(0, 1.0, n)  # depth inside the box, outer 1" band
            if edge == 0:
                p = np.stack([h - dpt, u], 1)
            elif edge == 1:
                p = np.stack([-h + dpt, u], 1)
            elif edge == 2:
                p = np.stack([u, h - dpt], 1)
            else:
                p = np.stack([u, -h + dpt], 1)
            th.append(o + p)
        th = np.concatenate(th)
        rows = plant(cj, profs, th, ratio=(ratio if name == "pandora" else 1.0))
        t = tally(rows, fld)
        out[name] = t
        log(
            f'band {name}: {t["planted"]} planted in the outer 1" band of the 4 edges, |mu|>0.1 in field {t["bright_in_field"]}, '
            f"lost {t['lost']}, SILENT {t['silent']}, flagged problems {t['flagged_problems']}"
        )
    return out


def all_roots(params, beta, ratio, box, h=0.02):
    ys = np.arange(box[0], box[1] + h, h)
    xs = np.arange(box[2], box[3] + h, h)
    P = np.stack(np.meshgrid(ys, xs, indexing="ij"), -1).reshape(-1, 2)
    b = np.asarray(P - ratio * np.asarray(SJ.defl_B(params, jnp.asarray(P))))
    best = P[np.argsort(np.hypot(*(b - beta).T))[:400]]

    def F(z):
        return z - ratio * SJ.defl_B(params, z[None])[0] - jnp.asarray(beta)

    @jax.vmap
    def nt(x):
        def body(_, x):
            J = jax.jacfwd(F)(x)
            dx = -jnp.linalg.solve(J, F(x))
            L = jnp.sqrt((dx * dx).sum())
            xn = x + dx * jnp.minimum(1.0, 0.05 / jnp.maximum(L, 1e-300))
            return jnp.where(jnp.all(jnp.isfinite(xn)), xn, x)

        x = jax.lax.fori_loop(0, 60, body, x)
        J = jax.jacfwd(F)(x)
        return x, jnp.sqrt((F(x) ** 2).sum()), J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]

    x, r, d = [np.asarray(v) for v in nt(jnp.asarray(best))]
    roots = []
    for xi, ri, di in zip(x, r, d):
        if ri < 1e-9 and not any(np.hypot(*(xi - q)) < 1e-7 for q, _ in roots):
            roots.append((xi, 1.0 / di))
    return roots


def test_domain(log):
    rng = np.random.default_rng(11)
    fld, scale = {"origin": [0.0, 0.0], "size": 100.0}, 2.0
    host = [
        al.mp.dPIEMassB0Sph(centre=(0.3, -0.2), ra=3.0, rs=150.0, b0=20.0),
        al.mp.ExternalShear(gamma_1=0.05, gamma_2=0.02),
    ]
    mc = np.array([14.0, 9.0])
    variants = {
        "dPIE ra 0.6 > rs 0.3": al.mp.dPIEMassB0Sph(centre=tuple(mc), ra=0.6, rs=0.3, b0=1.0),
        "dPIE ra 0.3 < rs 0.6 (control)": al.mp.dPIEMassB0Sph(
            centre=tuple(mc), ra=0.3, rs=0.6, b0=1.0
        ),
        "dPIE ra == rs 0.4": al.mp.dPIEMassB0Sph(centre=tuple(mc), ra=0.4, rs=0.4, b0=1.0),
        "dPIE b0 -1": (
            al.mp.dPIEMassB0Sph(centre=tuple(mc), ra=0.3, rs=0.6, b0=1.0),
            ("dpie", "b0"),
        ),
        "zero-core dPIE b0 -1": (
            al.mp.dPIEMassB0Sph(centre=tuple(mc), ra=0.0, rs=5.0, b0=1.0),
            ("dpie", "b0"),
        ),
        "SIS b -1": (al.mp.IsothermalSph(centre=tuple(mc), einstein_radius=1.0), ("sis", "b")),
        "SIE b -1": (
            al.mp.Isothermal(centre=tuple(mc), ell_comps=(0.1, 0.0), einstein_radius=1.0),
            ("sie", "b"),
        ),
        "NFW kappa_s -0.3": (
            al.mp.NFWSph(centre=tuple(mc), kappa_s=0.3, scale_radius=2.0),
            ("nfw", "ks"),
        ),
        "NFW rs -2": (al.mp.NFWSph(centre=tuple(mc), kappa_s=0.3, scale_radius=2.0), ("nfw", "rs")),
        "elliptical dPIE pieces sign-flipped (ra > rs equivalent)": (
            al.mp.dPIEMassB0(centre=tuple(mc), ell_comps=(0.0, 0.2), ra=0.3, rs=0.6, b0=1.0),
            ("pie", "amp"),
        ),
    }
    # negative amplitudes are rejected by some library constructors (validate_positive_finite), but under jit a fit's
    # parameters reach the solver as traced numbers: the variants flip the sign in the stacked parameters directly
    out = {}
    cj = solver(fld, scale)
    for name, mem in variants.items():
        mod = None
        if isinstance(mem, tuple):
            mem, mod = mem
        profs = host + [mem]
        params = params_of(profs)
        if mod is not None:
            params[mod[0]][mod[1]] = -params[mod[0]][mod[1]]
        th = mc + rng.normal(0, 0.8, (24, 2))
        betas = np.asarray(th - np.asarray(SJ.defl_B(params, jnp.asarray(th))))
        ok_b = np.all(np.isfinite(betas), 1)
        if not ok_b.any():  # e.g. ra == rs: NaN deflection everywhere; the solve must still flag
            res = (
                solve(
                    cj,
                    profs,
                    th[:32],
                    np.ones(32) if len(th) >= 32 else np.ones(len(th)),
                    params=params,
                )
                if False
                else solve(cj, profs, np.concatenate([th, th[:8]]), np.ones(32), params=params)
            )
            out[name] = {
                "sources": 0,
                "images": None,
                "lost": None,
                "silent": 0,
                "refused_all": bool(np.all(res["refused"])),
                "flagged_all": bool(all(flagged(res, j) for j in range(32))),
                "domain_ok": bool(SJ.domain_ok(params)),
                "note": "deflection non-finite everywhere (library and backend B)",
            }
            log(
                f"domain {name}: deflection non-finite, every solve flagged {out[name]['flagged_all']}, refused {out[name]['refused_all']}"
            )
            continue
        th, betas = th[ok_b], betas[ok_b]
        res = solve(
            cj,
            profs,
            np.concatenate([betas, np.repeat(betas[:1], 32 - len(betas), 0)])
            if len(betas) < 32
            else betas,
            np.ones(max(32, len(betas))),
            params=params,
        )
        tot = lost = silent = 0
        for j, b in enumerate(betas):
            try:
                roots = all_roots(params, b, 1.0, (mc[0] - 4, mc[0] + 4, mc[1] - 4, mc[1] + 4))
            except Exception:
                roots = [(th[j], 1.0)]
            bright = [x for x, m in roots if np.isfinite(m) and abs(m) > 0.1]
            im = images(res, j)
            ls = [x for x in bright if (np.hypot(*(im - x).T).min() if len(im) else np.inf) > 0.01]
            tot += len(bright)
            lost += len(ls)
            silent += len(ls) if not flagged(res, j) else 0
        out[name] = {
            "sources": int(len(betas)),
            "images": tot,
            "lost": lost,
            "silent": silent,
            "refused_all": bool(np.all(res["refused"][: len(betas)])),
            "domain_ok": bool(SJ.domain_ok(params)),
        }
        log(
            f"domain {name}: {len(betas)} sources, {tot} images |mu|>0.1 (brute force), lost {lost}, SILENT {silent}, refused "
            f"{out[name]['refused_all']}"
        )
    return out


def test_property(log, n_models=180, n_tri=300):
    """Random single profiles with amplitudes and (ra, rs) across the real line; for each triangle: refused, or
    eps >= true error (max over 325 barycentric points of the backend-B interpolation error)."""
    import test_bounds_jax as tb

    rng = np.random.default_rng(31)
    lam = tb.bary_grid()
    bnd = SJ.Bounds(SJ.build_tables(), mode="jax")
    stats = {}
    for m in range(n_models):
        c = tuple(rng.uniform(-3, 3, 2))
        sgn = lambda: float(rng.choice([-1, 1]))
        kind = ["sis", "sie", "dpie", "dpie0", "nfw", "edpie"][m % 6]
        if kind == "sis":
            prof, sc = (
                al.mp.IsothermalSph(centre=c, einstein_radius=float(10 ** rng.uniform(-1.5, 0.5))),
                1.0,
            )
        elif kind == "sie":
            q = float(rng.uniform(0.2, 0.99))
            f = (1 - q) / (1 + q)
            prof, sc = (
                al.mp.Isothermal(
                    centre=c,
                    ell_comps=(0.0, f),
                    einstein_radius=float(10 ** rng.uniform(-1.5, 0.5)),
                ),
                1.0,
            )
        elif kind == "dpie":
            a_, b_ = float(10 ** rng.uniform(-2, 1)), float(10 ** rng.uniform(-2, 1))
            prof, sc = (
                al.mp.dPIEMassB0Sph(centre=c, ra=a_, rs=b_, b0=float(10 ** rng.uniform(-1, 0.5))),
                min(a_, b_),
            )
        elif kind == "dpie0":
            prof, sc = (
                al.mp.dPIEMassB0Sph(
                    centre=c,
                    ra=0.0,
                    rs=float(10 ** rng.uniform(-1, 1.5)),
                    b0=float(10 ** rng.uniform(-1, 0.5)),
                ),
                0.1,
            )
        elif kind == "nfw":
            prof, sc = (
                al.mp.NFWSph(
                    centre=c,
                    kappa_s=float(rng.uniform(0.05, 0.5)),
                    scale_radius=float(10 ** rng.uniform(0, 1.5)),
                ),
                1.0,
            )
        else:
            a_, b_ = float(10 ** rng.uniform(-2, 1)), float(10 ** rng.uniform(-2, 1))
            prof, sc = (
                al.mp.dPIEMassB0(
                    centre=c,
                    ell_comps=(0.0, 0.2),
                    ra=min(a_, b_),
                    rs=max(a_, b_),
                    b0=float(10 ** rng.uniform(-1, 0.5)),
                ),
                min(a_, b_),
            )
        try:
            par = params_of([prof])
        except ValueError:
            stats.setdefault(
                kind,
                {
                    "models": 0,
                    "triangles": 0,
                    "refused_models": 0,
                    "violations_unrefused": 0,
                    "python_refused": 0,
                },
            )["python_refused"] += 1
            continue
        # random signs on the stacked parameters (library constructors reject some negative values; traced ones are not checked)
        flips = {
            "sis": [("sis", "b")],
            "sie": [("sie", "b")],
            "dpie": [("dpie", "b0")],
            "dpie0": [("dpie", "b0"), ("dpie", "rs")],
            "nfw": [("nfw", "ks"), ("nfw", "rs")],
            "edpie": [("pie", "amp")],
        }[kind]
        for f_, k_ in flips:
            par[f_][k_] = par[f_][k_] * sgn()
        ok = bool(SJ.domain_ok(par))
        V, s, contain = tb.random_triangles(rng, np.asarray(c, float), abs(sc), n_tri)
        pts = np.einsum("pk,nkd->npd", lam, V)
        A = np.asarray(SJ.defl_B(par, jnp.asarray(pts.reshape(-1, 2)))).reshape(pts.shape)
        Av = np.asarray(SJ.defl_B(par, jnp.asarray(V.reshape(-1, 2)))).reshape(V.shape)
        err = np.hypot(*(A - np.einsum("pk,nkd->npd", lam, Av)).transpose(2, 0, 1))
        true = np.max(np.where(np.isfinite(err), err, np.inf), axis=1)
        tot, _ = bnd.eps_parts(par, {}, jnp.asarray(V.mean(1)), jnp.asarray(V), jnp.asarray(s))
        eps = np.asarray(tot)
        viol = ~(eps * (1 + 1e-9) + 1e-12 >= true)  # NaN eps or true -> violation unless refused
        st = stats.setdefault(
            kind,
            {
                "models": 0,
                "triangles": 0,
                "refused_models": 0,
                "violations_unrefused": 0,
                "python_refused": 0,
            },
        )
        st["models"] += 1
        st["triangles"] += n_tri
        st["refused_models"] += int(not ok)
        st["violations_unrefused"] += int(viol.sum()) if ok else 0
        st.setdefault("violations_refused_models", 0)
        st["violations_refused_models"] += int(viol.sum()) if not ok else 0
    tot_v = sum(v["violations_unrefused"] for v in stats.values())
    log(
        "property (amplitudes and ra, rs across the real line): "
        + "; ".join(
            f"{k}: {v['models']} models ({v['refused_models']} refused by the traced predicate, {v['python_refused']} at construction), "
            f"{v['triangles']} triangles, violations in unrefused models {v['violations_unrefused']} (in refused: {v.get('violations_refused_models', 0)})"
            for k, v in stats.items()
        )
        + f"; TOTAL unrefused violations {tot_v}"
    )
    return stats


def test_centre(log):
    """Finding 9: x = c (zero-core centre) is a root of the implemented map for beta = c - r alpha_rest(c)."""
    out = {}
    fld, scale = {"origin": [0.0, 0.0], "size": 7.0}, 0.4
    cases_ = {
        "SIE + shear": [
            al.mp.Isothermal(centre=(0.0, 0.0), ell_comps=(0.1, 0.05), einstein_radius=1.6),
            al.mp.ExternalShear(gamma_1=0.1, gamma_2=-0.03),
        ],
        "SIS + shear": [
            al.mp.IsothermalSph(centre=(0.0, 0.0), einstein_radius=1.6),
            al.mp.ExternalShear(gamma_1=0.1, gamma_2=-0.03),
        ],
        "SIE (offset lattice vertex) + shear": [
            al.mp.Isothermal(
                centre=(0.123456, -0.2345), ell_comps=(0.1, 0.05), einstein_radius=1.2
            ),
            al.mp.ExternalShear(gamma_1=0.15, gamma_2=0.05),
        ],
        "elliptical zero-core dPIE + shear": [
            al.mp.dPIEMassB0(centre=(0.0, 0.0), ell_comps=(0.1, 0.05), ra=0.0, rs=20.0, b0=1.6),
            al.mp.ExternalShear(gamma_1=0.1, gamma_2=-0.03),
        ],
    }
    for name, profs in cases_.items():
        params = params_of(profs)
        c = np.asarray(profs[0].centre, float)
        beta = np.asarray(
            c - np.asarray(SJ.defl_B(params, jnp.asarray(c[None])))[0]
        )  # alpha_p(c) = 0 in B
        for tag, cfg in (("fixed", CFG5), ("old_lattice", CFG_OLD)):
            cj = solver(fld, scale, cfg)
            res = solve(cj, profs, np.repeat(beta[None], 2, 0), np.ones(2))
            im = images(res, 0)
            d = np.hypot(*(im - c).T).min() if len(im) else np.inf
            out[f"{name}/{tag}"] = {
                "centre_returned": bool(d < 1e-8),
                "flagged": flagged(res, 0),
                "n_images": int(len(im)),
                "n_unresolved": int(res["n_unresolved"][0]),
                "n_faint": int(res["n_faint"][0]),
            }
            log(
                f"centre {name} {tag}: x = c returned {out[name + '/' + tag]['centre_returned']} (dist {d:.1e}), flagged "
                f"{out[name + '/' + tag]['flagged']}, images {len(im)}, unresolved {int(res['n_unresolved'][0])}, faint {int(res['n_faint'][0])}"
            )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("test", choices=["edge", "band", "domain", "property", "centre"])
    ap.add_argument("--n", type=int, default=1000)
    a = ap.parse_args()
    lines = []

    def log(m):
        print(m, flush=True)
        lines.append(m)

    t0 = time.time()
    out = {
        "edge": test_edge,
        "domain": test_domain,
        "property": test_property,
        "centre": test_centre,
    }.get(a.test)
    res = test_band(log, a.n) if a.test == "band" else out(log)
    res = {"result": res, "wall_s": time.time() - t0, "config": CFG5}
    (cs.RESULTS / f"review_fixes_{a.test}.json").write_text(
        json.dumps(res, indent=1, default=float)
    )
    R.progress(f"review fix test {a.test}: " + " | ".join(lines)[:1800])


if __name__ == "__main__":
    main()
