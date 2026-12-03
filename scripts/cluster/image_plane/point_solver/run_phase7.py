"""Phase 7 (2026-11-30): realistic A2744 sets, losses in flagged solves, slots by scale.

usage:
  python run_phase7.py validate <set> --configs C [--fallback FB] [--half tune|val]   (as run_phase6.validate, + phase-7 sets)
  python run_phase7.py planted <set> --configs C [--n 300]                           (as run_phase6.planted, + loss diagnosis)
Results in results/phase7/, milestones in results/_progress_phase7.md.
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import argparse
import json
import time

import numpy as np
import jax
import jax.numpy as jnp

import cases as cs
import run_certified_jax as rcj
import run_phase6 as R6
import solver_certified_jax as SJ

OUT = cs.RESULTS / "phase7"
PROG = cs.RESULTS / "_progress_phase7.md"
R6.OUT = OUT
R6.PROG = PROG
P5 = "K128_s0.01_ck_kn32_cc64_sr4_cr256_mf0.1_p5"
F2 = "K512_s0.01_ck_kn64_cc512_sr4_cr1024_mf0.1_p5_pc_kc_fs512_fc_co"
F2B = "K1024_s0.0025_ck_kn64_cc512_sr4_cr2048_mf0.1_p5_pc_kc_fs1024_fc_co"
F1 = "K512_s0.01_ck_kn32_cc256_sr4_cr512_mf0.1_p5_pc_kc_fs512"
PHASE7_SETS = ("real_a2744_ell", "real_a2744_ell_zc", "real_members_sweep")
_set_problems6 = R6.set_problems


def progress(msg):
    R6.progress(msg)


def set_problems(name):
    if name in PHASE7_SETS:
        import cases_phase7 as C7

        return C7.load(name), 2.0
    return _set_problems6(name)


R6.set_problems = set_problems  # run_phase6.planted / validate use the module global


def _numpy_file(name):
    if name in PHASE7_SETS:
        return None, OUT / f"{name}__numpy7.json"
    old, new6 = R6._numpy_file(name)
    # phase-6 NumPy runs are reused read-only; new ones go to phase7/
    return (new6 if new6.exists() else old), OUT / f"{name}__numpy7.json"


def numpy_solve(name, probs, scale, labels):
    """Uncapped NumPy certified solver on the given labels; cached in results/phase7/<name>__numpy7.json; earlier
    phases' stored runs are reused read-only (phase-5 and phase-6 files)."""
    import solver_certified as SC

    have = {}
    o5, _ = R6._numpy_file(name)
    for f in (o5, cs.RESULTS / "phase6" / f"{name}__numpy6.json"):
        if f is not None and f.exists():
            have.update(json.loads(f.read_text()))
    new_f = OUT / f"{name}__numpy7.json"
    mine = json.loads(new_f.read_text()) if new_f.exists() else {}
    have.update(mine)
    todo = [p for p in probs if p.label in labels and p.label not in have]
    progress(f"numpy {name}: {len(labels)} wanted, {len(todo)} to solve (load {R6.load_avg():.1f})")
    cache, t0, last = {}, time.time(), time.time()
    ell = name.startswith(("ell_", "real_"))
    for p in todo:
        key = (id(p.lensmap.raw_tracer), p.lensmap.source_redshift)
        if key not in cache:
            cache.clear()
            if ell:
                import bounds_elliptical as BE

                lm_s = BE.stable_lensmap(p.lensmap)
                cache[key] = (lm_s, BE.lens_bounds_e(lm_s))
            else:
                import bounds as B

                cache[key] = (p.lensmap, B.lens_bounds(p.lensmap))
        lm, lb = cache[key]
        t1 = time.time()
        o = SC.solve_certified(lm, p.beta, p.field, SC.CertConfig(scale=scale, mode="full"), lb=lb)
        mine[p.label] = {
            "refused": bool(o.get("refused")),
            "roots": o.get("roots", []),
            "n_unresolved": len(o.get("unresolved", [])),
            "peak_kept": o.get("peak_kept"),
            "wall_s": time.time() - t1,
        }
        have[p.label] = mine[p.label]
        if time.time() - last > 60:
            OUT.mkdir(parents=True, exist_ok=True)
            new_f.write_text(json.dumps(mine, default=float))
            last = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    new_f.write_text(json.dumps(mine, default=float))
    progress(f"numpy {name}: solved {len(todo)} in {time.time() - t0:.0f} s")
    return have


R6.numpy_solve = numpy_solve


# ----------------------------------------------------------------------------- loss diagnosis (part B)
def _in_tri(V, t, tol=1e-9):
    """V (N,3,2), t (2,) -> mask of triangles containing t (barycentric >= -tol, relative to the side)."""
    a, b, c = V[:, 0], V[:, 1], V[:, 2]
    v0, v1, v2 = b - a, c - a, t[None] - a
    d00 = (v0 * v0).sum(1)
    d01 = (v0 * v1).sum(1)
    d11 = (v1 * v1).sum(1)
    d20 = (v2 * v0).sum(1)
    d21 = (v2 * v1).sum(1)
    den = d00 * d11 - d01 * d01
    with np.errstate(all="ignore"):
        v = (d11 * d20 - d01 * d21) / den
        w = (d00 * d21 - d01 * d20) / den
    u = 1 - v - w
    return (u >= -tol) & (v >= -tol) & (w >= -tol)


def diagnose(res, j, t, mu_t, match):
    """Why is the image t of plant j not returned? Order: not kept by the search (with search overflow or not), proven
    empty by the cut test, kept but not a Newton slot, Newton not converged, converged to the zero-core centre (never
    returned, flags), converged elsewhere (another root / point), left the cell (conv, not within 2 s_stop), de-duplicated,
    |mu| cut at the Newton point, outside the field."""
    g = {
        k: np.asarray(v[j])
        for k, v in res.items()
        if hasattr(v, "shape") and np.ndim(v) >= 1 and np.shape(v)[0] == len(res["overflow"])
    }
    fV, fv = g["final_V"], g["final_valid"]
    fcut = g.get("final_cut", np.zeros_like(fv))
    inS = _in_tri(fV, t) & fv
    d = {
        "search_overflow": bool(g["search_overflow"]),
        "newton_overflow": bool(g["newton_overflow"]),
        "n_unresolved": int(g["n_unresolved"]),
        "mu": float(mu_t),
    }
    if not inS.any():
        d["cause"] = "not_kept_search_overflow" if d["search_overflow"] else "not_kept"
        return d
    if (inS & ~fcut).sum() == 0:
        d["cause"] = "cut_excluded"
        return d
    nV, nv = g["newton_V"], g["newton_valid"]
    inN = _in_tri(nV, t) & nv
    if not inN.any():
        d["cause"] = "not_newton_slot"
        return d
    ks = np.nonzero(inN)[0]
    rows = []
    for k in ks:
        x = g["newton_x"][k]
        rows.append(
            {
                "slot": int(k),
                "dist_x_plant": float(np.hypot(*(x - t))),
                "conv": bool(g["conv_mask"][k]),
                "near": bool(g["near_mask"][k]),
                "ball_ok": bool(g["ball_ok_mask"][k]),
                "at_c": bool(g["atc_mask"][k]),
                "dup": bool(g["dup_mask"][k]),
                "root": bool(g["root_valid"][k]),
                "image": bool(g["image_valid"][k]),
                "mu_x": float(g["mu_all"][k]),
                "unresolved": bool(g["unresolved_mask"][k]),
                "side": float(np.hypot(*(nV[k, 0] - nV[k, 1]))),
                "cell": nV[k].tolist(),
                "x": x.tolist(),
            }
        )
    d["slots"] = rows
    r = rows[0]
    if not r["conv"]:
        d["cause"] = "newton_not_converged"
    elif r["at_c"]:
        d["cause"] = "converged_to_zero_core_centre"
    elif r["dist_x_plant"] > match:
        d["cause"] = "converged_elsewhere" + ("_left_cell" if not r["near"] else "")
    elif not r["near"]:
        d["cause"] = "left_cell"
    elif r["dup"]:
        d["cause"] = "deduplicated"
    elif not r["image"]:
        d["cause"] = "mu_cut_or_field"
    else:
        d["cause"] = "returned_but_unmatched"
    return d


def solve_profiles(cj, profiles, betas, ratios):
    """test_review_fixes.solve with the structure the slot rules need in info."""
    import test_review_fixes as TR

    model = {"params": TR.params_of(profiles), "bdata": {}}
    n_ed = sum(type(p).__name__ in SJ.EDPIE_CLASSES for p in profiles)
    info = {"n_profiles": len(profiles) + n_ed, "n_mass": len(profiles), "n_edpie": n_ed}
    src = {
        "beta": jnp.asarray(np.asarray(betas, float).reshape(-1, 2)),
        "ratio": jnp.asarray(np.asarray(ratios, float).reshape(-1)),
    }
    return jax.tree_util.tree_map(np.asarray, cj.solve(model, src, info))


def planted(name, cfg, n=300, seed=616, match=1e-6, tag="", check_uncert=True):
    """run_phase6.planted (the same plants for the same seed), plus, for every lost plant, diagnose(): why it is lost.
    Also counts returned images in flagged solves that are uncertified (ball test failed)."""
    import test_review_fixes as TR
    import bounds as B

    probs, scale = set_problems(name)
    rng = np.random.default_rng(seed)
    pick = [
        probs[i] for i in sorted(rng.choice(len(probs), size=min(n, len(probs)), replace=False))
    ]
    fld = probs[0].field
    cj = make_cj(cfg, fld, scale)
    o, h = np.asarray(fld["origin"], float), 0.5 * fld["size"]
    st = {
        "set": name,
        "config": cfg,
        "problems": len(pick),
        "planted": 0,
        "bright_in_field": 0,
        "lost": 0,
        "silent": 0,
        "flagged_solves": 0,
        "by_kind": {},
        "mu_0.1_0.3": 0,
        "causes": {},
        "returned_uncertified": 0,
        "returned": 0,
    }
    examples, diags = [], []
    rcj._RATIO.clear()
    t0 = time.time()
    for ip, p in enumerate(pick):
        if ip and ip % 20 == 0:
            jax.clear_caches()
            cj._solve = jax.jit(cj._solve_impl, static_argnums=2)
        profs = [q for q, _ in B.mass_profiles(p.lensmap)]
        ratio = rcj.ratio_of(p.lensmap)[0]
        params = TR.params_of(profs)
        cents = np.array(
            [
                np.asarray(getattr(q, "centre", (0.0, 0.0)), float)
                for q in profs
                if hasattr(q, "centre")
            ]
        ).reshape(-1, 2)
        th = [("uniform", o + rng.uniform(-h, h, 2))]
        if len(cents):
            c = cents[rng.integers(len(cents))]
            th.append(("near_centre", c + rng.normal(0, 1.0, 2) * (2.0 if scale > 1 else 0.3)))
            c = cents[0]
            u = rng.normal(size=2)
            u /= np.hypot(*u)
            rr = np.linspace(0.01, h, 400)
            P = c + rr[:, None] * u
            _, det = TR.beta_det(params, jnp.asarray(P), jnp.asarray(np.full(len(P), ratio)))
            det = np.asarray(det)
            k = np.nonzero(np.sign(det[1:]) != np.sign(det[:-1]))[0]
            if len(k):
                i = k[rng.integers(len(k))]
                th.append(("near_critical", P[i] + rng.normal(0, 1.0, 2) * 0.5 * (rr[1] - rr[0])))
        cored, zero = [], []
        pp = params.get("pie")
        if pp is not None and pp["amp"].shape[0]:
            for c, a_, cr in zip(
                np.asarray(pp["c"]), np.asarray(pp["amp"]), np.asarray(pp["core"])
            ):
                if a_ > 0:
                    cored.append((c, cr))
        pd = params["dpie"]
        for c, ra, rs, b0 in zip(
            np.asarray(pd["c"]), np.asarray(pd["ra"]), np.asarray(pd["rs"]), np.asarray(pd["b0"])
        ):
            (cored.append((c, min(ra, rs))) if ra > 0 else zero.append((c, b0)))
        for f in ("sis", "sie"):
            for c, b in zip(np.asarray(params[f]["c"]), np.asarray(params[f]["b"])):
                zero.append((c, b))

        def target(kind, c, rlo, rhi):
            r_ = 10 ** rng.uniform(np.log10(rlo), np.log10(rhi), 400)
            a_ = rng.uniform(0, 2 * np.pi, 400)
            X = c + r_[:, None] * np.stack([np.sin(a_), np.cos(a_)], 1)
            _, det = TR.beta_det(params, jnp.asarray(X), jnp.asarray(np.full(len(X), ratio)))
            mu = np.abs(1.0 / np.asarray(det))
            okb = np.isfinite(mu) & (np.abs(X - o).max(1) <= h)
            w = np.nonzero(okb & (mu > 0.1) & (mu <= 0.3))[0]
            if len(w):
                th.append((kind, X[w[rng.integers(len(w))]]))
                return
            w = np.nonzero(okb & (mu > 0.1))[0]
            if len(w):
                th.append((kind + "_above", X[w[np.argmin(mu[w])]]))

        if cored:
            c, cr = cored[rng.integers(len(cored))]
            target("core_in", c, 1e-4 * cr, cr)
            c, cr = cored[rng.integers(len(cored))]
            target("core_beside", c, cr, 30 * cr)
        if zero:
            c, b = zero[rng.integers(len(zero))]
            target("zero_beside", c, 1e-3 * b, 0.3 * b)
        T = np.array([t for _, t in th])
        b_, det = [
            np.asarray(v)
            for v in TR.beta_det(params, jnp.asarray(T), jnp.asarray(np.full(len(T), ratio)))
        ]
        mu = 1.0 / det
        S = 8
        bb = np.concatenate([b_, np.repeat(b_[:1], S - len(b_), 0)])
        res = solve_profiles(cj, profs, bb, np.full(S, ratio))
        if (
            check_uncert and "image_certified" in res
        ):  # 2026-12-02: every returned uncertified image: real?
            lm_x = None
            for j in range(len(th)):
                iv_ = res["image_valid"][j]
                for i in np.nonzero(iv_ & ~res["image_certified"][j])[0]:
                    lm_x = exact_map(p) if lm_x is None else lm_x
                    ok, resid = is_real_image(lm_x, b_[j], np.asarray(res["images"][j][i], float))
                    st["uncert_checked"] = st.get("uncert_checked", 0) + 1
                    st["uncert_not_real"] = st.get("uncert_not_real", 0) + int(not ok)
                    if not ok:
                        st.setdefault("uncert_not_real_examples", []).append(
                            {
                                "label": p.label,
                                "kind": th[j][0],
                                "x": np.asarray(res["images"][j][i]).tolist(),
                                "resid": resid,
                                "repair": bool(i >= len(res["ball_ok_mask"][j])),
                            }
                        )
        for j in range(len(th)):  # 2026-12-02: duplicates among returned images (< 1e-6")
            iv_ = np.asarray(res["image_valid"][j], bool)
            I_ = np.asarray(res["images"][j], float)[iv_]
            idx = np.nonzero(iv_)[0]
            n0_ = len(res["ball_ok_mask"][j])
            for a_ in range(len(I_)):
                if len(I_) > 1 and np.any(np.hypot(*(I_[:a_] - I_[a_]).T) < 1e-6):
                    st["dup_images"] = st.get("dup_images", 0) + 1
                    st["dup_repair"] = st.get("dup_repair", 0) + int(idx[a_] >= n0_)
        for j, (kind, t) in enumerate(th):
            st["planted"] += 1
            if not (np.isfinite(mu[j]) and abs(mu[j]) > 0.1 and np.abs(t - o).max() <= h):
                continue
            st["bright_in_field"] += 1
            st["mu_0.1_0.3"] += int(abs(mu[j]) <= 0.3)
            kd = st["by_kind"].setdefault(kind, {"bright": 0, "lost": 0, "silent": 0, "flagged": 0})
            kd["bright"] += 1
            im = TR.images(res, j)
            dd = np.hypot(*(im - t).T).min() if len(im) else np.inf
            fl = TR.flagged(res, j)
            kd["flagged"] += int(fl)
            st["flagged_solves"] += int(fl)
            iv = res["image_valid"][j]
            st["returned"] += int(iv.sum())
            st["returned_uncertified"] += (
                int((iv & ~res["image_certified"][j]).sum()) if "image_certified" in res else 0
            )
            st["returned_repair"] = st.get("returned_repair", 0) + int(
                iv[len(res["ball_ok_mask"][j]) :].sum()
            )
            if dd > max(match, 1e-7 * (1 + abs(mu[j]))):
                st["lost"] += 1
                kd["lost"] += 1
                if not fl:
                    st["silent"] += 1
                    kd["silent"] += 1
                dg = diagnose(res, j, t, mu[j], max(match, 1e-7 * (1 + abs(mu[j]))))
                st["causes"][dg["cause"]] = st["causes"].get(dg["cause"], 0) + 1
                dg.update(
                    label=p.label,
                    kind=kind,
                    theta=t.tolist(),
                    flagged=fl,
                    nearest_returned=float(dd),
                )
                diags.append(dg)
                if len(examples) < 30:
                    examples.append(
                        {
                            "label": p.label,
                            "kind": kind,
                            "theta": t.tolist(),
                            "mu": float(mu[j]),
                            "flagged": fl,
                            "nearest_returned": float(dd),
                            "cause": dg["cause"],
                        }
                    )
    st["examples_lost"] = examples
    st["diagnoses"] = diags
    st["wall_s"] = time.time() - t0
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"planted_{name}__{cfg}{tag}.json").write_text(json.dumps(st, indent=1, default=float))
    msg = (
        f"planted {name} {cfg}{tag}: {st['problems']} problems, {st['planted']} planted, |mu| > 0.1 in field {st['bright_in_field']} "
        f"({st['mu_0.1_0.3']} with |mu| in (0.1, 0.3]), lost {st['lost']}, SILENT {st['silent']}, in flagged solves "
        f"{st['flagged_solves']}; causes {json.dumps(st['causes'])}; returned images {st['returned']} (uncertified "
        f"{st['returned_uncertified']}, duplicates {st.get('dup_images', 0)} ({st.get('dup_repair', 0)} repair), checked real {st.get('uncert_checked', 0) - st.get('uncert_not_real', 0)} of {st.get('uncert_checked', 0)}); by kind {json.dumps({k: (v['bright'], v['lost'], v['silent']) for k, v in st['by_kind'].items()})} "
        f"({st['wall_s']:.0f} s)"
    )
    print(msg, flush=True)
    progress(msg)
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("set", nargs="?")
    ap.add_argument("--configs", default=P5)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--fallback", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--base", default=None)
    ap.add_argument("--sub", type=int, default=None)
    ap.add_argument(
        "--no-check",
        action="store_true",
        help="planted: skip the dense-search check of uncertified images",
    )
    a = ap.parse_args()
    cfgs = a.configs.split(",")
    if a.cmd == "planted":
        for c in cfgs:
            planted(a.set, c, a.n, tag=a.tag, check_uncert=not a.no_check)
    elif a.cmd == "validate":
        for c in cfgs:
            R6.validate(a.set, c, a.fallback)
    elif a.cmd == "identity":
        identity7()
    elif a.cmd == "val7":
        val7(a.set, cfgs[0], a.fallback, a.base, sub=a.sub)
    else:
        raise SystemExit(a.cmd)


# ----------------------------------------------------------------------------- part B: are returned uncertified points real?
def exact_map(p):
    """The exact model's lens map in NumPy (library deflections; elliptical dPIEs through bounds_elliptical's stable
    formulas, which avoid the library's NaN points), independent of the JAX solver's deflection code."""
    if any(
        type(q).__name__ in SJ.EDPIE_CLASSES
        for q, _ in __import__("bounds").mass_profiles(p.lensmap)
    ):
        import bounds_elliptical as BE

        return BE.stable_lensmap(p.lensmap)
    return p.lensmap


def is_real_image(lm, beta, x, box=2e-3, n=5, iters=40, tol=1e-6):
    """Dense local Newton search with the exact NumPy map: n x n starts in a +-box square round x (plus x itself),
    FD-Jacobian Newton; True if some start converges (|beta(x') - beta| < 1e-9") to x' within tol of x."""
    g = np.linspace(-box, box, n)
    P = np.concatenate(
        [x[None], np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2) + x[None]]
    )
    beta = np.asarray(beta, float)
    for it in range(iters):
        F = lm.beta(P) - beta[None]
        J = lm.jacobian(P, step=min(1e-7, 1e-3 * box))
        with np.errstate(all="ignore"):
            d = np.linalg.solve(J, F[..., None])[..., 0]
        d = np.where(np.isfinite(d), d, 0.0)
        L = np.hypot(*d.T)
        d = d * np.minimum(1.0, box / np.maximum(L, 1e-300))[:, None]
        P = P - d
    F = lm.beta(P) - beta[None]
    ok = (np.hypot(*F.T) < 1e-9) & (np.hypot(*(P - x).T) <= tol)
    return bool(ok.any()), float(np.hypot(*(lm.beta(x[None])[0] - beta)))


# ----------------------------------------------------------------------------- configs with a slot rule (part C)
def make_cj(cfg, field_, scale):
    """CertifiedJax for a config name; token sl<NAME> = slot rule SJ.SLOT_RULES[NAME] (slots by scale / profile count; the
    K.. tokens are then only the fallback for keys the rule does not set)."""
    K, s_stop, opts = rcj.parse_config(cfg)
    rule = next((t[2:] for t in cfg.split("_") if t.startswith("sl")), None)
    if rule:
        opts["slot_rule"] = SJ.SLOT_RULES[rule]
    return SJ.CertifiedJax(
        field_, scale, s_stop=s_stop, K=K, backend="B", tables=SJ.build_tables(), **opts
    )


def run_config(probs, cfg, scale, models_per_chunk=12):
    """run_phase6.run_config with make_cj (slot rules)."""
    cj = make_cj(cfg, probs[0].field, scale)
    t0 = time.perf_counter()
    groups = rcj.group_by_model(probs)
    res, tc = {}, {}
    for i in range(0, len(groups), models_per_chunk):
        sub = [p for g in groups[i : i + models_per_chunk] for p in g]
        r, t = rcj.run_solver(cj, sub)
        res.update(r)
        for k, v in t.items():
            tc.setdefault(k, v)
        if len(groups) > models_per_chunk:
            jax.clear_caches()
            cj._solve = jax.jit(cj._solve_impl, static_argnums=2)
    return cj, res, time.perf_counter() - t0, tc


R6.run_config = run_config


def _same(a, b):
    """b (with repair) leaves a's outputs untouched: flags, counts and a's images as the leading part of b's."""
    keys = (
        "refused",
        "overflow",
        "search_overflow",
        "newton_overflow",
        "cut_overflow",
        "n_unresolved",
        "n_faint",
        "n_pass_max",
    )
    if any(a.get(k) != b.get(k) for k in keys):
        return False
    A, Bi = (
        np.asarray(a["images"], float).reshape(-1, 2),
        np.asarray(b["images"], float).reshape(-1, 2),
    )
    if len(Bi) < len(A):
        return False
    return bool(len(A) == 0 or np.array_equal(A, Bi[: len(A)]))


def vs_numpy7(probs, res, npr, mu=0.1):
    """run_phase6.vs_numpy plus duplicates (returned images beyond the one-to-one matches that still lie within 1e-3" of a
    NumPy root) and losses in flagged solves."""
    tot = {
        "compared": 0,
        "numpy_images": 0,
        "lost": 0,
        "silent": 0,
        "extra": 0,
        "dup": 0,
        "lost_flagged": 0,
        "numpy_unresolved": 0,
    }
    ex = []
    for p in probs:
        n = npr.get(p.label)
        o = res[p.label]
        if n is None or n.get("refused") or o["refused"]:
            continue
        oo, h = np.asarray(p.field["origin"], float), 0.5 * p.field["size"]
        Rr = np.asarray(
            [
                r["position"]
                for r in n["roots"]
                if abs(r["mu"]) > mu and np.abs(np.asarray(r["position"]) - oo).max() <= h
            ],
            float,
        ).reshape(-1, 2)
        Nall = np.asarray([r["position"] for r in n["roots"]], float).reshape(-1, 2)
        I = np.asarray(o["images"], float).reshape(-1, 2)
        m = R6._one_to_one(Rr, I, R6.MATCH_NP)
        lost = len(Rr) - len(m)
        near = [
            (np.hypot(*(Nall - im).T).min() if len(Nall) else np.inf) <= R6.MATCH_NP for im in I
        ]
        extra = sum(1 for v in near if not v)
        matched_I = {j for _, j in m}
        dup = sum(
            1
            for j, v in enumerate(near)
            if v
            and j not in matched_I
            and (len(Rr) and np.hypot(*(Rr - I[j]).T).min() <= R6.MATCH_NP)
        )
        fl = R6.flagged(o)
        tot["compared"] += 1
        tot["numpy_images"] += len(Rr)
        tot["lost"] += lost
        tot["silent"] += 0 if fl else lost
        tot["lost_flagged"] += lost if fl else 0
        tot["extra"] += extra
        tot["dup"] += dup
        tot["numpy_unresolved"] += int((n.get("n_unresolved") or 0) > 0)
        if lost or extra or dup:
            ex.append({"label": p.label, "lost": lost, "extra": extra, "dup": dup, "flagged": fl})
    tot["examples"] = ex[:80]
    return tot


def val7(name, cfg, fb_cfg, base_cfg=None, n_random=60, seed=626, check_uncert=10**9, sub=None):
    # 2026-12-02: check_uncert raised from 100 to all (every returned uncertified image is checked); sub = N: a random
    # subsample of whole models (seed 7070) with about N problems, written as val_<set>_subN__<cfg>.json (load on the
    # shared laptop made full wild sets multi-hour).
    """Part B / C validation of one set: run_phase6.validate's scoring (oracle where it exists, uncapped NumPy on every
    flagged, every acted-on and 60 random problems, fallback on what is flagged) for cfg; if base_cfg is given (cfg without
    the repair) also: every problem's flags and leading images identical (the repair changes nothing else), images lost
    in flagged solves before (base) and after (cfg); returned UNCERTIFIED images checked against the exact model by a
    dense local Newton search (all repair extras, up to check_uncert others)."""
    OUT.mkdir(parents=True, exist_ok=True)
    rcj._RATIO.clear()
    probs, scale = set_problems(name)
    full_name, n_full = name, len(probs)
    if sub and sub < len(probs):
        groups = rcj.group_by_model(probs)
        order = np.random.default_rng(7070).permutation(len(groups))
        keep, n = [], 0
        for g in order:
            if n >= sub:
                break
            keep.append(g)
            n += len(groups[g])
        probs = [p for g in sorted(keep) for p in groups[g]]
        name = f"{name}_sub{sub}"
    cj, res, wall, tc = run_config(probs, cfg, scale)
    s = R6.summarise_rows(probs, res, cj.K)
    s.update(
        set=name,
        full_set=full_name,
        full_set_problems=n_full,
        config=cfg,
        wall_s=wall,
        load=R6.load_avg(),
        compile_s=[float(v) for v in tc.values()],
    )
    s["slots_K"] = sorted({int(r.get("slots_K", cj.K)) for r in res.values() if not r["refused"]})
    s["images_returned"] = int(sum(len(r["images"]) for r in res.values()))
    s["images_uncertified"] = int(
        sum(
            int(
                (
                    ~np.asarray(r.get("images_certified", np.ones(len(r["images"]), bool)), bool)
                ).sum()
            )
            for r in res.values()
        )
    )
    s["repair_images"] = int(sum(r.get("n_repair_images", 0) for r in res.values()))
    res0 = None
    if base_cfg:
        rcj._RATIO.clear()
        _, res0, wall0, _ = run_config(probs, base_cfg, scale)
        s["base"] = {
            "config": base_cfg,
            "wall_s": wall0,
            "changed_problems": sum(not _same(res0[p.label], res[p.label]) for p in probs),
        }
    truth = None
    try:
        import truth as tr

        truth = tr.load_truth(full_name if not full_name.startswith("wild_") else "__none__")
    except Exception:
        truth = None
    scored = [p for p in probs if truth is not None and p.truth_key in truth["problems"]]
    if scored:
        so, rows = rcj.score(full_name, scored, truth, res, "JAXB_" + cfg)
        s["oracle"] = {
            k: so[k]
            for k in (
                "problems",
                "roots_in_field_accepted_problems",
                "lost_in_field",
                "silent_losses",
                "spurious",
                "duplicates",
                "lost_in_flagged_problems",
            )
        }
        s["oracle"]["silent_list"] = [
            {"label": r["label"], "lost": r["lost_list"]} for r in rows if r["silent_loss"]
        ]
        if res0 is not None:
            so0, _ = rcj.score(full_name, scored, truth, res0, "JAXB_" + base_cfg)
            s["base"]["oracle_lost_in_flagged"] = so0["lost_in_flagged_problems"]
            s["base"]["oracle_spurious"], s["base"]["oracle_duplicates"] = (
                so0["spurious"],
                so0["duplicates"],
            )
    npr = None
    if not full_name.startswith(
        (
            "galaxy",
            "simple",
            "viz_",
            "pandora",
            "field_edge",
            "high_mag",
            "member_",
            "open_fold",
            "smooth_",
            "two_plane",
        )
    ):
        rng = np.random.default_rng(seed)
        lab = [p.label for p in probs]
        want = {l for l in lab if R6.flagged(res[l]) and not res[l]["refused"]}
        acted = [
            l
            for l in lab
            if sum(res[l].get("n_faint_keep_levels") or [0]) > 0
            or sum(res[l].get("n_core_cut_levels") or [0]) > 0
            or (res[l].get("n_faint") or 0) > 0
            or res[l].get("n_repair_images", 0) > 0
        ]
        want |= (
            set(rng.choice(acted, size=min(len(acted), n_random), replace=False).tolist())
            if acted
            else set()
        )
        want |= set(rng.choice(lab, size=min(len(lab), n_random), replace=False).tolist())
        for f in (
            R6._numpy_file(full_name)[0],
            cs.RESULTS / "phase6" / f"{full_name}__numpy6.json",
        ):
            if f is not None and f.exists():
                want |= set(json.loads(f.read_text())) & set(lab)
        npr = numpy_solve(full_name, probs, scale, want)
        sub = [p for p in probs if p.label in want]
        s["vs_numpy"] = vs_numpy7(sub, res, npr)
        s["vs_numpy"]["acted_problems"] = len(acted)
        if res0 is not None:
            v0 = vs_numpy7(sub, res0, npr)
            s["base"]["numpy_lost_in_flagged"] = v0["lost_flagged"]
            s["base"]["numpy_extra"], s["base"]["numpy_dup"] = v0["extra"], v0["dup"]
    # returned uncertified images: real images of the exact model?
    chk = {
        "checked_repair": 0,
        "not_real_repair": 0,
        "checked_other": 0,
        "not_real_other": 0,
        "examples": [],
    }
    t1 = time.time()
    byl = {p.label: p for p in probs}
    others = []
    for l, r in res.items():
        if r["refused"] or "images_certified" not in r:
            continue
        cert = np.asarray(r["images_certified"], bool)
        I = np.asarray(r["images"], float).reshape(-1, 2)
        n0 = len(I) - int(r.get("n_repair_images", 0))
        for i in np.nonzero(~cert)[0]:
            (others.append((l, i)) if i < n0 else None)
            if i >= n0:
                lm = exact_map(byl[l])
                ok, resid = is_real_image(lm, byl[l].beta, I[i])
                chk["checked_repair"] += 1
                chk["not_real_repair"] += int(not ok)
                if not ok and len(chk["examples"]) < 20:
                    chk["examples"].append(
                        {"label": l, "x": I[i].tolist(), "resid": resid, "repair": True}
                    )
    rng = np.random.default_rng(seed + 1)
    for j in (
        rng.choice(len(others), size=min(check_uncert, len(others)), replace=False)
        if others
        else []
    ):
        l, i = others[j]
        lm = exact_map(byl[l])
        ok, resid = is_real_image(
            lm, byl[l].beta, np.asarray(res[l]["images"], float).reshape(-1, 2)[i]
        )
        chk["checked_other"] += 1
        chk["not_real_other"] += int(not ok)
        if not ok and len(chk["examples"]) < 20:
            chk["examples"].append(
                {
                    "label": l,
                    "x": np.asarray(res[l]["images"])[i].tolist(),
                    "resid": resid,
                    "repair": False,
                }
            )
    chk["wall_s"] = time.time() - t1
    s["uncertified_check"] = chk
    fl = [p for p in probs if R6.flagged(res[p.label]) and not res[p.label]["refused"]]
    if fl and fb_cfg:
        rcj._RATIO.clear()
        cjf, resf, wallf, _ = run_config(fl, fb_cfg, scale)
        fb = {
            "flagged": len(fl),
            "still_flagged": sum(R6.flagged(resf[p.label]) for p in fl),
            "wall_s": wallf,
        }
        if scored:
            sf = [p for p in fl if p.truth_key in truth["problems"]]
            if sf:
                so2, _ = rcj.score(full_name, sf, truth, resf, "JAXB_" + fb_cfg)
                fb.update(
                    oracle_lost=so2["lost_in_field"],
                    oracle_silent=so2["silent_losses"],
                    oracle_spurious=so2["spurious"],
                )
        if npr is not None:
            v = vs_numpy7(fl, resf, npr)
            fb.update(
                numpy_lost=v["lost"],
                numpy_silent=v["silent"],
                numpy_extra=v["extra"],
                numpy_compared=v["compared"],
            )
        s["fallback"] = fb
    keep = {
        p.label: {
            k: (v if not isinstance(v, np.ndarray) else v.tolist())
            for k, v in res[p.label].items()
            if k not in ("final_V", "final_valid", "info")
        }
        for p in probs
    }
    (OUT / f"val_{name}__{cfg}.json").write_text(
        json.dumps({"summary": s, "rows": keep}, default=float)
    )
    msg = f"val7 {name} {cfg}: {json.dumps({k: v for k, v in s.items() if k not in ('config',)}, default=float)}"
    print(msg, flush=True)
    progress(msg)
    return s


def identity7(cfg=F2, sets=("galaxy", "galaxy_subhalo", "simple", "viz_cluster", "pandora")):
    """Phase-7 code, phase-6 configuration (second freeze) vs the stored phase-6 runs (results/phase6/val_<set>__<cfg>.json):
    images, flags and per-level counts per problem."""
    out = {}
    for case in sets:
        rcj._RATIO.clear()
        probs, scale = set_problems(case)
        cj, res, wall, _ = run_config(probs, cfg, scale)
        old = json.loads((cs.RESULTS / "phase6" / f"val_{case}__{cfg}.json").read_text())["rows"]
        d_img = d_flag = d_cnt = 0
        for p in probs:
            r, o = res[p.label], old[p.label]
            a, b = (
                np.asarray(r["images"], float).reshape(-1, 2),
                np.asarray(o["images"], float).reshape(-1, 2),
            )
            if a.shape != b.shape or (len(a) and np.abs(a - b).max() > 0):
                d_img += 1
            if any(
                r.get(k) != o.get(k)
                for k in (
                    "overflow",
                    "n_unresolved",
                    "n_faint",
                    "refused",
                    "cut_overflow",
                    "search_overflow",
                    "newton_overflow",
                )
            ):
                d_flag += 1
            if any(
                list(np.asarray(r.get(k)).ravel()) != list(np.asarray(o.get(k)).ravel())
                for k in ("n_pass_levels", "n_cut_levels", "n_kept_final", "n_need_newton")
            ):
                d_cnt += 1
        out[case] = {
            "problems": len(probs),
            "image_differences": d_img,
            "flag_differences": d_flag,
            "count_differences": d_cnt,
        }
        print(case, out[case], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "identity_phase6.json").write_text(json.dumps(out, indent=1))
    progress(f"identity: phase-7 code, second freeze {cfg} vs the stored phase-6 runs: {out}")


if __name__ == "__main__":
    main()
