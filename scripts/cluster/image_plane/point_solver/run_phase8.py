"""Phase 8 (2026-12-02): validate the wired elliptical NFW (family nfwe) on the frozen sets of cases_nfwe.py.

usage:
  python run_phase8.py truth <set> [--models N]          lattice oracle on the STABLE tracer -> results/truth/<set>.json
  python run_phase8.py numpy <set>                       uncapped NumPy certified solver (stable tracer, NB.lens_bounds_x),
                                                         every problem -> results/phase8/<set>__numpy8.json
  python run_phase8.py val <set> --configs C [--fallback FB] [--half tune|val]
  python run_phase8.py planted <set> --configs C [--half val]
Truth is never the library's HK24 or CSE route. Scoring as phase 7 (one-to-one at 1e-3" vs NumPy, oracle scoring of
run_certified_jax.score, |mu| > 0.1 in the field box). Results in results/phase8/, milestones in results/_progress_phase8.md.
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

import cases as cs
import cases_nfwe as C8
import run_certified_jax as rcj
import run_phase6 as R6
import run_phase7 as R7
import solver_certified_jax as SJ

OUT = cs.RESULTS / "phase8"
PROG = cs.RESULTS / "_progress_phase8.md"
R6.OUT = R7.OUT = OUT
R6.PROG = R7.PROG = PROG
FROZEN = "K128_s0.01_ck_sr4_mf0.1_p5_pc_kc_fc_co_slR7_rp4-4-6-20"
FREEZE2 = "K512_s0.01_ck_kn64_cc512_sr4_cr1024_mf0.1_p5_pc_kc_fs512_fc_co"
FALLBACK = "K256_s0.0025_ck_sr4_mf0.1_p5_pc_kc_fc_co_slR7B"  # phase 7 RB (the fallback)


def progress(msg):
    with open(PROG, "a") as fh:
        fh.write(f"- {time.strftime('%Y-%m-%d %H:%M')} {msg}\n")
    print(msg, flush=True)


def set_problems(name, half=None):
    probs = C8.load(name)
    if half:
        probs = [p for p in probs if C8.half_of(p.label) == half]
    return probs, C8.SCALE[name]


def exact_map(p):
    """The exact model's NumPy lens map on the STABLE kernels (elliptical NFW and dPIE)."""
    return C8.stable_problems([p])[0].lensmap


R7.exact_map = exact_map


# ----------------------------------------------------------------------------- truth
def truth(name, models=None):
    import truth as tr

    probs, _ = set_problems(name)
    if models is not None:
        probs = [p for p in probs if int(p.meta["draw"][1:]) < models]
    sp = C8.stable_problems(probs)
    t0 = time.time()
    tr.compute(name, sp, log=lambda *x: print(*x, flush=True))
    progress(
        f"truth {name}: oracle (stable tracer) on {len(sp)} problems ({time.time() - t0:.0f} s)"
    )


def numpy_truth(name, probs=None):
    """Uncapped NumPy certified solver on every problem (cached)."""
    import solver_certified as SC
    import nfw_elliptical_bounds as NB

    f = OUT / f"{name}__numpy8.json"
    have = json.loads(f.read_text()) if f.exists() else {}
    if probs is None:
        probs, _ = set_problems(name)
    todo = [p for p in probs if p.label not in have]
    if not todo:
        return have
    scale = C8.SCALE[name]
    sp = C8.stable_problems(todo)
    t0, last, cache = time.time(), time.time(), {}
    for p in sp:
        k = id(p.lensmap.raw_tracer)
        if k not in cache:
            cache.clear()
            cache[k] = NB.lens_bounds_x(p.lensmap)
        lb = cache[k]
        t1 = time.time()
        o = SC.solve_certified(
            p.lensmap, p.beta, p.field, SC.CertConfig(scale=scale, mode="full"), lb=lb
        )
        have[p.label] = {
            "refused": bool(o.get("refused")),
            "roots": o.get("roots", []),
            "n_unresolved": len(o.get("unresolved", [])),
            "unresolved": [
                {"centroid": np.asarray(u["centroid"]).tolist()} for u in o.get("unresolved", [])
            ][:20],
            "missing": o.get("missing"),
            "peak_kept": o.get("peak_kept"),
            "wall_s": time.time() - t1,
        }
        if time.time() - last > 60:
            f.write_text(json.dumps(have, default=float))
            last = time.time()
    f.write_text(json.dumps(have, default=float))
    nu = sum(1 for p in todo if have[p.label]["n_unresolved"])
    progress(
        f"numpy {name}: {len(todo)} solved ({sum(have[p.label]['refused'] for p in todo)} refused, {nu} unresolved) "
        f"in {time.time() - t0:.0f} s"
    )
    return have


# ----------------------------------------------------------------------------- geometry of the model
def nfw_geometry(p):
    """[(centre (2,), foci [(2,), (2,)], r_s)] of the model's elliptical NFWs; member / other centres."""
    import bounds as B
    import nfw_elliptical as NE

    nf, others = [], []
    for q, _ in B.mass_profiles(p.lensmap):
        if type(q).__name__ in SJ.NFWE_CLASSES:
            pc = NE.params_of(q)
            c = np.array(pc["c"])
            e = math.sqrt(max((1 - pc["q"]) * (1 + pc["q"]), 0.0))
            ph = math.radians(pc["phi"])
            u = np.array([math.sin(ph), math.cos(ph)]) * e * pc["rs"]
            nf.append((c, [c + u, c - u], pc["rs"]))
        elif hasattr(q, "centre"):
            others.append(np.asarray(q.centre, float))
    return nf, np.array(others).reshape(-1, 2)


def flag_cause(p, r, npr_row):
    """Why is a problem flagged: refused / overflow kind / unresolved cells near an NFW centre, a focus, another profile
    centre, or elsewhere (distance of each unresolved cell centroid)."""
    if r["refused"]:
        return "refused"
    if r.get("search_overflow"):
        return "search_overflow"
    if r.get("newton_overflow"):
        return "newton_overflow"
    if r.get("cut_overflow"):
        return "cut_overflow"
    if (r.get("n_unresolved") or 0) == 0:
        return "overflow_other" if r.get("overflow") else "none"
    nf, oth = nfw_geometry(p)
    causes = []
    for cen in r.get("unresolved_centroids") or []:
        cen = np.asarray(cen, float)
        dn = min([np.hypot(*(cen - c)) for c, _, _ in nf] or [np.inf])
        df = min([np.hypot(*(cen - f)) for _, fs, _ in nf for f in fs] or [np.inf])
        do = np.hypot(*(oth - cen).T).min() if len(oth) else np.inf
        if dn <= 0.02:  # the NFW centre's neighbourhood (cells of the last levels round the cusp)
            causes.append("nfw_centre")
        elif df <= 1e-3:
            causes.append("nfw_focus")
        elif do <= 1e-2:
            causes.append("member_centre")
        else:
            causes.append("elsewhere")
    return "unresolved:" + "+".join(sorted(set(causes)))


def central_cost(probs, res, npr):
    """Images near an NFW centre (NumPy truth roots with |mu| > 0.1 within 0.05 r_s of a centre): found? and the final
    kept cells within 1 side of them (the cells the central image costs at the last level)."""
    rows = []
    for p in probs:
        r, n = res[p.label], npr.get(p.label)
        if r["refused"] or n is None or n.get("refused"):
            continue
        nf, _ = nfw_geometry(p)
        fV = np.asarray(r.get("final_V", np.zeros((0, 3, 2))), float)
        fv = np.asarray(r.get("final_valid", np.zeros(0, bool)), bool)
        G = fV[fv].mean(1) if fv.any() else np.zeros((0, 2))
        for rt in n["roots"]:
            x = np.asarray(rt["position"], float)
            for c, _, rs in nf:
                dc = float(np.hypot(*(x - c)))
                if dc <= 0.05 * rs:
                    I = np.asarray(r["images"], float).reshape(-1, 2)
                    found = bool(len(I) and np.hypot(*(I - x).T).min() <= 1e-3)
                    rows.append(
                        {
                            "label": p.label,
                            "dist_centre": dc,
                            "mu": float(rt["mu"]),
                            "bright": abs(rt["mu"]) > 0.1,
                            "returned": found,
                            "final_cells_within_0.05": int((np.hypot(*(G - x).T) <= 0.05).sum())
                            if len(G)
                            else 0,
                            "final_cells_total": int(fv.sum()),
                            "n_pass_levels": r.get("n_pass_levels"),
                            "flagged": R6.flagged(r),
                        }
                    )
    return rows


def oracle_with_exact_mu(name, probs, T):
    """The oracle's roots with their magnification recomputed from the exact Jacobian (stable kernel + Keeton-integral
    Jacobian of nfw_elliptical_jac, via the solver's deflection): the oracle's finite-difference Jacobian is wrong next to
    an NFW centre (at a root exactly on the centre it gives |mu| ~ 0.1 where the true mu is 0). Records the changes."""
    import copy
    import test_review_fixes as TR
    import bounds as B

    T = copy.deepcopy(T)
    ch = []
    byk = {p.truth_key: p for p in probs}
    for k, rec in T["problems"].items():
        p = byk.get(k)
        if p is None or not rec["roots"]:
            continue
        params = TR.params_of([q for q, _ in B.mass_profiles(p.lensmap)])
        X = np.array([r["position"] for r in rec["roots"]], float)
        ratio = rcj.ratio_of(p.lensmap)[0]
        _, det = TR.beta_det(params, jnp.asarray(X), jnp.asarray(np.full(len(X), ratio)))
        for r, d in zip(rec["roots"], np.asarray(det)):
            mu = float(1.0 / d) if d != 0 else 0.0
            if (abs(r["magnification"]) > 0.1) != (abs(mu) > 0.1):
                ch.append(
                    {
                        "label": p.label,
                        "x": r["position"],
                        "mu_oracle": r["magnification"],
                        "mu_exact": mu,
                    }
                )
            r["magnification"] = mu
    T["mu_changes"] = ch
    if ch:
        progress(
            f"{name}: oracle |mu| > 0.1 classification changed by the exact Jacobian for {len(ch)} roots: {json.dumps(ch[:6])}"
        )
    return T


# ----------------------------------------------------------------------------- validation
def val(name, cfg, fb_cfg=None, half=None, tag=""):
    rcj._RATIO.clear()
    probs, scale = set_problems(name, half)
    cj, res, wall, tc = R7.run_config(probs, cfg, scale)
    s = R6.summarise_rows(probs, res, cj.K)
    s.update(
        set=name,
        half=half,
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
    # oracle (where a truth file exists)
    import truth as tr

    T = oracle_with_exact_mu(name, probs, tr.load_truth(name))
    scored = [p for p in probs if p.truth_key in T["problems"]]
    if scored:
        so, rows = rcj.score(name, scored, T, res, "JAXB_" + cfg)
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
        s["oracle"]["spurious_list"] = [
            {"label": r["label"], "spurious": r["spurious_list"]} for r in rows if r["spurious"]
        ]
        s["oracle"]["mu_changes"] = T.get("mu_changes", [])
    # NumPy truth on every problem
    npr = numpy_truth(name, probs)
    s["vs_numpy"] = R7.vs_numpy7(probs, res, npr)
    s["numpy_unresolved_problems"] = sum(
        1 for p in probs if (npr[p.label].get("n_unresolved") or 0) > 0
    )
    s["numpy_refused_problems"] = sum(1 for p in probs if npr[p.label].get("refused"))
    # every returned uncertified image: a real image of the exact (stable) model?
    chk = {"checked": 0, "not_real": 0, "examples": []}
    byl = {p.label: p for p in probs}
    for l, r in res.items():
        if r["refused"] or "images_certified" not in r:
            continue
        I = np.asarray(r["images"], float).reshape(-1, 2)
        for i in np.nonzero(~np.asarray(r["images_certified"], bool))[0]:
            ok, resid = R7.is_real_image(exact_map(byl[l]), byl[l].beta, I[i])
            chk["checked"] += 1
            chk["not_real"] += int(not ok)
            if not ok and len(chk["examples"]) < 20:
                chk["examples"].append({"label": l, "x": I[i].tolist(), "resid": resid})
    s["uncertified_check"] = chk
    # flags and their causes
    s["flag_causes"] = {}
    s["flag_list"] = []
    for p in probs:
        r = res[p.label]
        if R6.flagged(r):
            c = flag_cause(p, r, npr.get(p.label))
            s["flag_causes"][c] = s["flag_causes"].get(c, 0) + 1
            s["flag_list"].append(
                {
                    "label": p.label,
                    "cause": c,
                    "half": C8.half_of(p.label),
                    "unresolved_centroids": r.get("unresolved_centroids"),
                    "meta": {k: p.meta.get(k) for k in ("centre_offset", "q")},
                }
            )
    s["central"] = central_cost(probs, res, npr)
    # per half
    s["halves"] = {}
    for h in ("tune", "val"):
        ph = [p for p in probs if C8.half_of(p.label) == h]
        if ph:
            sh = R6.summarise_rows(ph, res, cj.K)
            sh["vs_numpy"] = {
                k: v for k, v in R7.vs_numpy7(ph, res, npr).items() if k != "examples"
            }
            s["halves"][h] = sh
    # fallback on what is flagged (not refused)
    fl = [p for p in probs if R6.flagged(res[p.label]) and not res[p.label]["refused"]]
    if fl and fb_cfg:
        rcj._RATIO.clear()
        _, resf, wallf, _ = R7.run_config(fl, fb_cfg, scale)
        v = R7.vs_numpy7(fl, resf, npr)
        s["fallback"] = {
            "config": fb_cfg,
            "flagged": len(fl),
            "still_flagged": sum(R6.flagged(resf[p.label]) for p in fl),
            "numpy_lost": v["lost"],
            "numpy_silent": v["silent"],
            "numpy_extra": v["extra"],
            "wall_s": wallf,
            "still_flagged_causes": {},
        }
        for p in fl:
            if R6.flagged(resf[p.label]):
                c = flag_cause(p, resf[p.label], npr.get(p.label))
                s["fallback"]["still_flagged_causes"][c] = (
                    s["fallback"]["still_flagged_causes"].get(c, 0) + 1
                )
    keep = {
        p.label: {
            k: (v if not isinstance(v, np.ndarray) else v.tolist())
            for k, v in res[p.label].items()
            if k not in ("final_V", "final_valid", "info")
        }
        for p in probs
    }
    suf = f"_{half}" if half else ""
    (OUT / f"val_{name}{suf}__{cfg}{tag}.json").write_text(
        json.dumps({"summary": s, "rows": keep}, default=float)
    )
    vn = s["vs_numpy"]
    msg = (
        f"val {name}{suf} {cfg}: problems {s['problems']}, refused {s['refused']}, flagged {s['flagged']} "
        f"({s['flagged_rate']:.1%}), overflow search/newton/cut {s['search_overflow']}/{s['newton_overflow']}/{s['cut_overflow']}, "
        f"unresolved {s['unresolved']}, peak {s['peak_kept']} (med {s['peak_kept_median']}, p90 {s['peak_kept_p90']}); "
        f"NumPy: compared {vn['compared']}, images {vn['numpy_images']}, lost {vn['lost']}, SILENT {vn['silent']}, extra {vn['extra']}, "
        f"dup {vn['dup']}, NumPy unresolved {s['numpy_unresolved_problems']}; oracle {json.dumps({k: v for k, v in s.get('oracle', {}).items() if not k.endswith('list')})}; "
        f"uncertified {chk['checked']} checked, {chk['not_real']} not real; flag causes {json.dumps(s['flag_causes'])}; "
        f"fallback {json.dumps({k: v for k, v in s.get('fallback', {}).items() if k != 'config'})}; wall {wall:.0f} s, load {s['load']:.1f}"
    )
    progress(msg)
    return s


# ----------------------------------------------------------------------------- planted images (task 5)
def planted(name, cfg, half="val", seed=818, match=1e-6, tag=""):
    """Choose theta, set beta = beta(theta) (the solver's own deflection), solve, require theta back. Up to 8 plants per
    problem (one solve): uniform, near the critical curve, near the RADIAL critical curve round an NFW centre, near an NFW
    centre (1e-8 .. 1e-2"), exactly on a focus, 1e-12 .. 1e-3 r_s from a focus, faint (|mu| 0.1 .. 0.3) where found, beside
    a member."""
    import test_review_fixes as TR
    import bounds as B

    probs, scale = set_problems(name, half)
    seen, pick = set(), []
    for p in probs:  # one problem per model (its first source plane)
        k = id(p.lensmap.raw_tracer)
        if k not in seen:
            seen.add(k)
            pick.append(p)
    if name == "nfwe_real_a2744":  # budget (2026-12-02): the 512-slot A2744 models, 8 of the 16
        pick = pick[:8]
    rng = np.random.default_rng(seed)
    fld = probs[0].field
    cj = R7.make_cj(cfg, fld, scale)
    o, h = np.asarray(fld["origin"], float), 0.5 * fld["size"]
    st = {
        "set": name,
        "half": half,
        "config": cfg,
        "problems": len(pick),
        "planted": 0,
        "bright_in_field": 0,
        "lost": 0,
        "silent": 0,
        "flagged_solves": 0,
        "by_kind": {},
        "causes": {},
        "returned": 0,
        "returned_uncertified": 0,
        "uncert_checked": 0,
        "uncert_not_real": 0,
        "dup_images": 0,
        "examples_lost": [],
    }
    rcj._RATIO.clear()
    t0 = time.time()
    for ip, p in enumerate(pick):
        if ip and ip % 12 == 0:
            jax.clear_caches()
            cj._solve = jax.jit(cj._solve_impl, static_argnums=2)
        profs = [q for q, _ in B.mass_profiles(p.lensmap)]
        ratio = rcj.ratio_of(p.lensmap)[0]
        params = TR.params_of(profs)
        nf, oth = nfw_geometry(p)
        bd = lambda X: [
            np.asarray(v)
            for v in TR.beta_det(
                params,
                jnp.asarray(np.asarray(X, float).reshape(-1, 2)),
                jnp.asarray(np.full(len(np.asarray(X).reshape(-1, 2)), ratio)),
            )
        ]
        th = [("uniform", o + rng.uniform(-h, h, 2))]
        c, fs, rs = nf[rng.integers(len(nf))]
        # critical curves along a random ray from the NFW centre: the innermost sign change is the radial curve
        u = rng.normal(size=2)
        u /= np.hypot(*u)
        rr = np.exp(np.linspace(math.log(1e-4 * rs), math.log(h), 600))
        P = c + rr[:, None] * u
        _, det = bd(P)
        kk = np.nonzero(np.sign(det[1:]) != np.sign(det[:-1]))[0]
        if len(kk):
            i0 = kk[0]
            th.append(
                ("near_radial_critical", P[i0] + (rr[i0 + 1] - rr[i0]) * rng.uniform(-0.5, 1.5) * u)
            )
            if len(kk) > 1:
                i1 = kk[rng.integers(1, len(kk))]
                th.append(
                    ("near_critical", P[i1] + (rr[i1 + 1] - rr[i1]) * rng.uniform(-0.5, 1.5) * u)
                )
        t_ = rng.uniform(0, 2 * np.pi)
        th.append(
            (
                "near_nfw_centre",
                c + 10 ** rng.uniform(-8, -2) * np.array([math.sin(t_), math.cos(t_)]),
            )
        )
        f = fs[rng.integers(2)]
        th.append(("on_focus", f.copy()))
        t_ = rng.uniform(0, 2 * np.pi)
        th.append(
            (
                "near_focus",
                f + rs * 10 ** rng.uniform(-12, -3) * np.array([math.sin(t_), math.cos(t_)]),
            )
        )
        if len(oth):
            mc = oth[rng.integers(len(oth))]
            X = mc + 10 ** rng.uniform(-2.5, 0.3, 300)[:, None] * np.stack(
                [np.sin(a_ := rng.uniform(0, 2 * np.pi, 300)), np.cos(a_)], 1
            )
            _, dX = bd(X)
            mu = np.abs(1 / dX)
            w = np.nonzero(
                np.isfinite(mu) & (mu > 0.1) & (mu <= 0.3) & (np.abs(X - o).max(1) <= h)
            )[0]
            if len(w):
                th.append(("faint_beside_member", X[w[rng.integers(len(w))]]))
            else:
                w = np.nonzero(np.isfinite(mu) & (mu > 0.1) & (np.abs(X - o).max(1) <= h))[0]
                if len(w):
                    th.append(("beside_member", X[w[rng.integers(len(w))]]))
        th = th[:8]
        T = np.array([t for _, t in th])
        b_, det = bd(T)
        mu = 1.0 / det
        S = 8
        bb = np.concatenate([b_, np.repeat(b_[:1], S - len(b_), 0)])
        res = R7.solve_profiles(cj, profs, bb, np.full(S, ratio))
        for j, (kind, t) in enumerate(th):
            st["planted"] += 1
            iv = np.asarray(res["image_valid"][j], bool)
            I = np.asarray(res["images"][j], float)
            for i in np.nonzero(iv & ~np.asarray(res["image_certified"][j], bool))[0]:
                ok, _ = R7.is_real_image(exact_map(p), b_[j], I[i])
                st["uncert_checked"] += 1
                st["uncert_not_real"] += int(not ok)
            Iv = I[iv]
            st["dup_images"] += sum(
                1 for a in range(len(Iv)) if a and np.any(np.hypot(*(Iv[:a] - Iv[a]).T) < 1e-6)
            )
            if not (np.isfinite(mu[j]) and abs(mu[j]) > 0.1 and np.abs(t - o).max() <= h):
                continue
            st["bright_in_field"] += 1
            kd = st["by_kind"].setdefault(
                kind, {"bright": 0, "lost": 0, "silent": 0, "flagged": 0, "mu": []}
            )
            kd["bright"] += 1
            kd["mu"].append(float(abs(mu[j])))
            dd = np.hypot(*(Iv - t).T).min() if len(Iv) else np.inf
            fl = TR.flagged(res, j)
            kd["flagged"] += int(fl)
            st["flagged_solves"] += int(fl)
            st["returned"] += int(iv.sum())
            st["returned_uncertified"] += int((iv & ~res["image_certified"][j]).sum())
            if dd > max(match, 1e-7 * (1 + abs(mu[j]))):
                st["lost"] += 1
                kd["lost"] += 1
                if not fl:
                    st["silent"] += 1
                    kd["silent"] += 1
                dg = R7.diagnose(res, j, t, mu[j], max(match, 1e-7 * (1 + abs(mu[j]))))
                st["causes"][dg["cause"]] = st["causes"].get(dg["cause"], 0) + 1
                if len(st["examples_lost"]) < 30:
                    st["examples_lost"].append(
                        {
                            "label": p.label,
                            "kind": kind,
                            "theta": t.tolist(),
                            "mu": float(mu[j]),
                            "flagged": fl,
                            "nearest_returned": float(dd),
                            "cause": dg["cause"],
                            "dist_nfw_centre": float(np.hypot(*(t - c))),
                        }
                    )
    for kd in st["by_kind"].values():
        m_ = kd.pop("mu")
        kd["mu_min"], kd["mu_median"] = (
            (float(min(m_)), float(np.median(m_))) if m_ else (None, None)
        )
    st["wall_s"] = time.time() - t0
    (OUT / f"planted_{name}_{half}__{cfg}{tag}.json").write_text(
        json.dumps(st, indent=1, default=float)
    )
    progress(
        f"planted {name} ({half}) {cfg}: {st['problems']} models, {st['planted']} planted, bright in field {st['bright_in_field']}, "
        f"lost {st['lost']}, SILENT {st['silent']}, in flagged solves {st['flagged_solves']}; causes {json.dumps(st['causes'])}; "
        f"returned {st['returned']} (uncertified {st['returned_uncertified']}; checked {st['uncert_checked']}, not real "
        f"{st['uncert_not_real']}; duplicates {st['dup_images']}); by kind "
        f"{json.dumps({k: (v['bright'], v['lost'], v['silent'], v['flagged']) for k, v in st['by_kind'].items()})} ({st['wall_s']:.0f} s)"
    )
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("set")
    ap.add_argument("--configs", default=FROZEN)
    ap.add_argument("--fallback", default=None)
    ap.add_argument("--half", default=None)
    ap.add_argument("--models", type=int, default=None)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.cmd == "truth":
        truth(a.set, a.models)
    elif a.cmd == "numpy":
        numpy_truth(a.set)
    elif a.cmd == "val":
        for c in a.configs.split(","):
            val(a.set, c, a.fallback, a.half, a.tag)
    elif a.cmd == "planted":
        planted(a.set, a.configs, a.half or "val", tag=a.tag)
    else:
        raise SystemExit(a.cmd)


if __name__ == "__main__":
    main()
