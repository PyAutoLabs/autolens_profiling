"""Phase 6 (2026-11-30): remedies for slot overflow on Lenstool-like cluster models, frozen validation.

usage:
  python run_phase6.py ell <set> --configs C1,C2     JAX configs on an elliptical set (ell_*), scored against the oracle where it
                                                     exists and against the stored uncapped NumPy roots (one-to-one 1e-3")
  python run_phase6.py tune <case> --configs ...     a tuning / grid set (rcj.load_set), scored against truth
  python run_phase6.py identity                      phase-6 code with no phase-6 option vs the stored phase-5 runs (5 tuning sets)
Results in results/phase6/, milestones in results/_progress_phase6.md.
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import argparse
import json
import subprocess
import time

import numpy as np
import jax.numpy as jnp

import cases as cs
import run_certified_jax as rcj
import solver_certified_jax as SJ

OUT = cs.RESULTS / "phase6"
PROG = cs.RESULTS / "_progress_phase6.md"
P5 = "K128_s0.01_ck_kn32_cc64_sr4_cr256_mf0.1_p5"
MATCH_NP = 1e-3


def head():
    import os

    if os.environ.get("PSR_GALAXY_COMMIT"):
        return os.environ["PSR_GALAXY_COMMIT"]
    return subprocess.run(
        ["git", "-C", __import__("_paths").GALAXY_REPO, "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
    ).stdout.strip()


def progress(msg):
    with open(PROG, "a") as fh:
        fh.write(f"- {time.strftime('%Y-%m-%d %H:%M')} [PyAutoGalaxy {head()}] {msg}\n")


def load_avg():
    return float(open("/proc/loadavg").read().split()[0])


def flagged(r):
    return bool(r.get("refused") or r.get("overflow") or (r.get("n_unresolved") or 0) > 0)


def run_config(probs, cfg, scale, models_per_chunk=12):
    """rcj.run_solver in chunks of models, jax.clear_caches() between chunks: sets whose models all differ in structure
    compile once per model, and the accumulated executables exhausted the process's memory maps (vm.max_map_count
    65530) on ell_members_p6 (abort) and in the property test (segfault in libgcc_s) on 2026-11-30."""
    import jax

    K, s_stop, opts = rcj.parse_config(cfg)
    cj = SJ.CertifiedJax(
        probs[0].field, scale, s_stop=s_stop, K=K, backend="B", tables=SJ.build_tables(), **opts
    )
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


def _one_to_one(A, Bp, tol):
    from scipy.optimize import linear_sum_assignment

    if not len(A) or not len(Bp):
        return []
    D = np.hypot(*(A[:, None] - Bp[None]).transpose(2, 0, 1))
    C = np.where(D <= tol, D, 1e6)
    r, c = linear_sum_assignment(C)
    return [(i, j) for i, j in zip(r, c) if D[i, j] <= tol]


def vs_numpy(probs, res, npr, mu=0.1):
    """JAX images vs uncapped NumPy roots (|mu| > mu, in the field box), one-to-one at 1e-3"."""
    tot = {
        "compared": 0,
        "numpy_images": 0,
        "lost": 0,
        "silent": 0,
        "extra": 0,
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
        m = _one_to_one(Rr, I, MATCH_NP)
        lost = len(Rr) - len(m)
        extra = sum(
            1 for im in I if (np.hypot(*(Nall - im).T).min() if len(Nall) else np.inf) > MATCH_NP
        )
        fl = flagged(o)
        tot["compared"] += 1
        tot["numpy_images"] += len(Rr)
        tot["lost"] += lost
        tot["silent"] += 0 if fl else lost
        tot["extra"] += extra
        tot["numpy_unresolved"] += int((n.get("n_unresolved") or 0) > 0)
        if lost or extra:
            ex.append({"label": p.label, "lost": lost, "extra": extra, "flagged": fl})
    tot["examples"] = ex[:50]
    return tot


def summarise_rows(probs, res, K):
    rows = [res[p.label] for p in probs]
    ok = [r for r in rows if not r["refused"]]
    s = {
        "problems": len(rows),
        "refused": sum(r["refused"] for r in rows),
        "overflow": sum(bool(r.get("overflow")) for r in ok),
        "search_overflow": sum(bool(r.get("search_overflow")) for r in ok),
        "newton_overflow": sum(bool(r.get("newton_overflow")) for r in ok),
        "cut_overflow": sum(bool(r.get("cut_overflow")) for r in ok),
        "unresolved": sum((r.get("n_unresolved") or 0) > 0 for r in ok),
        "faint_finish_problems": sum((r.get("n_faint") or 0) > 0 for r in ok),
        "faint_keep_problems": sum(sum(r.get("n_faint_keep_levels") or [0]) > 0 for r in ok),
        "faint_keep_cells": int(sum(sum(r.get("n_faint_keep_levels") or [0]) for r in ok)),
        "core_cut_cells": int(sum(sum(r.get("n_core_cut_levels") or [0]) for r in ok)),
        "flagged": sum(flagged(r) for r in rows),
        "peak_kept": max([r.get("n_pass_max") or 0 for r in ok] or [0]),
        "peak_kept_median": float(np.median([r.get("n_pass_max") or 0 for r in ok] or [0])),
        "peak_kept_p90": float(np.percentile([r.get("n_pass_max") or 0 for r in ok] or [0], 90)),
    }
    s["flagged_rate"] = s["flagged"] / max(s["problems"], 1)
    return s


def ell(case, configs, labels=None):
    import cases_elliptical as ce

    OUT.mkdir(parents=True, exist_ok=True)
    rcj._RATIO.clear()
    probs, truth = ce.load_set_e(case)
    if labels:
        probs = [p for p in probs if p.label in labels]
    npf = cs.RESULTS / "elliptical" / f"{case}__numpy.json"
    npr = json.loads(npf.read_text()) if npf.exists() else {}
    for cfg in configs:
        rcj._RATIO.clear()
        cj, res, wall, tc = run_config(probs, cfg, 2.0)
        s = summarise_rows(probs, res, cj.K)
        scored = [p for p in probs if p.truth_key in truth["problems"]]
        so, rows = rcj.score(case, scored, truth, res, "JAXB_" + cfg) if scored else ({}, [])
        s.update(
            {
                "oracle_" + k: so.get(k)
                for k in (
                    "roots_in_field_accepted_problems",
                    "lost_in_field",
                    "silent_losses",
                    "spurious",
                    "duplicates",
                )
            }
        )
        s["oracle_problems"] = len(scored)
        s["vs_numpy"] = vs_numpy(probs, res, npr)
        s.update(wall_s=wall, compile_s=list(tc.values()), load=load_avg(), config=cfg, set=case)
        keep = {
            p.label: {
                k: (v if not isinstance(v, np.ndarray) else v.tolist())
                for k, v in res[p.label].items()
                if k not in ("final_V", "final_valid", "info")
            }
            for p in probs
        }
        tag = "" if not labels else "_subset"
        (OUT / f"{case}__{cfg}{tag}.json").write_text(
            json.dumps({"summary": s, "rows": keep}, default=float)
        )
        msg = (
            f"ell {case}{tag} {cfg}: {s['problems']} problems, overflow {s['overflow']} (search {s['search_overflow']}, Newton "
            f"{s['newton_overflow']}, cut {s['cut_overflow']}), unresolved {s['unresolved']}, flagged {s['flagged']} "
            f"({100 * s['flagged_rate']:.1f} %), peak kept {s['peak_kept']} (median {s['peak_kept_median']:.0f}, p90 "
            f"{s['peak_kept_p90']:.0f}), faint-keep cells {s['faint_keep_cells']} in {s['faint_keep_problems']} problems, "
            f"core-cut cells {s['core_cut_cells']}; oracle ({s['oracle_problems']} problems, {s['oracle_roots_in_field_accepted_problems']} "
            f"images): lost {s['oracle_lost_in_field']}, SILENT {s['oracle_silent_losses']}, spurious {s['oracle_spurious']}, dup "
            f"{s['oracle_duplicates']}; vs NumPy ({s['vs_numpy']['compared']} problems, {s['vs_numpy']['numpy_images']} images): lost "
            f"{s['vs_numpy']['lost']}, SILENT {s['vs_numpy']['silent']}, extra {s['vs_numpy']['extra']} ({wall:.0f} s, load {s['load']:.1f})"
        )
        print(msg, flush=True)
        progress(msg)


def tune(case, configs):
    OUT.mkdir(parents=True, exist_ok=True)
    for cfg in configs:
        rcj._RATIO.clear()
        probs, truth = rcj.load_set(case)
        scale = rcj.START[probs[0].meta["scale"]]
        cj, res, wall, tc = run_config(probs, cfg, scale)
        s, rows = rcj.score(case, probs, truth, res, "JAXB_" + cfg)
        s6 = summarise_rows(probs, res, cj.K)
        for r in rows:
            o = res[r["label"]]
            r["search_overflow"], r["newton_overflow"] = (
                o.get("search_overflow"),
                o.get("newton_overflow"),
            )
            r["n_faint_keep_levels"], r["n_core_cut_levels"] = (
                o.get("n_faint_keep_levels"),
                o.get("n_core_cut_levels"),
            )
        s.update(p6=s6, wall_s=wall, load=load_avg())
        (OUT / f"{case}__JAXB_{cfg}.json").write_text(
            json.dumps({"summary": s, "problems": rows}, indent=1, default=float)
        )
        msg = (
            f"tune {case} {cfg}: {s['problems']} problems (refused {s['refused']}), in-field images {s['roots_in_field_accepted_problems']}, "
            f"lost in field {s['lost_in_field']}, SILENT {s['silent_losses']}, spur {s['spurious']}, dup {s['duplicates']}, overflow "
            f"{s['overflow_problems']} (search {s6['search_overflow']} / Newton {s6['newton_overflow']} / cut {s6['cut_overflow']}), "
            f"unresolved {s['unresolved_problems']}, faint(finish) {s['faint_problems']}, faint-keep cells {s6['faint_keep_cells']} "
            f"({s6['faint_keep_problems']} problems), core-cut cells {s6['core_cut_cells']}, flagged {s6['flagged']}, peak "
            f"{s['peak_pass_max']} ({wall:.0f} s)"
        )
        print(msg, flush=True)
        progress(msg)


def identity():
    """phase-6 code, phase-5 configuration (no phase-6 token) vs the stored phase-5 grid runs, the 5 tuning sets."""
    out = {}
    for case in rcj.TUNING:
        rcj._RATIO.clear()
        probs, truth = rcj.load_set(case)
        scale = rcj.START[probs[0].meta["scale"]]
        cj, res, wall, _ = run_config(probs, P5, scale)
        s, rows = rcj.score(case, probs, truth, res, "JAXB_" + P5)
        old = {
            r["label"]: r
            for r in json.loads((cs.RESULTS / "phase5" / f"{case}__JAXB_{P5}.json").read_text())[
                "problems"
            ]
        }
        d_img = d_flag = d_cnt = 0
        for r in rows:
            o = old[r["label"]]
            a, b = (
                np.asarray(r["images"], float).reshape(-1, 2),
                np.asarray(o["images"], float).reshape(-1, 2),
            )
            if a.shape != b.shape or (len(a) and np.abs(np.sort(a, 0) - np.sort(b, 0)).max() > 0):
                d_img += 1
            if any(
                r.get(k) != o.get(k)
                for k in ("overflow", "n_unresolved", "n_faint", "refused", "cut_overflow")
            ):
                d_flag += 1
            if any(
                r.get(k) != o.get(k)
                for k in ("n_pass_levels", "n_cut_levels", "n_kept_final", "n_need_newton")
            ):
                d_cnt += 1
        out[case] = {
            "problems": len(rows),
            "image_differences": d_img,
            "flag_differences": d_flag,
            "count_differences": d_cnt,
        }
        print(case, out[case], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "identity_phase5.json").write_text(json.dumps(out, indent=1))
    progress(
        f"identity: phase-6 code, {P5} (no phase-6 option) vs stored phase-5 runs, 5 tuning sets: {out}"
    )


def library(case, solvers=("tri_prod", "tri_fine"), n_models=None):
    """Part D: the library triangle PointSolver (library-equivalent NumPy, run_validation's tri_prod 1.0" / tri_fine
    0.25") on an elliptical set, scored against the oracle (problems with oracle truth only). The library elliptical
    dPIE is used as it is; per problem we record whether any traced lattice vertex was non-finite and, per lost
    image, whether the library deflection is non-finite anywhere on a 21 x 21 grid of +-0.5" round it."""
    import cases_elliptical as ce
    import run_validation as rv
    import score_generic as sg

    OUT.mkdir(parents=True, exist_ok=True)
    probs, truth = ce.load_set_e(case)
    probs = [p for p in probs if p.truth_key in truth["problems"]]
    for solver in solvers:
        fn, cfgd = rv.make_fn(solver, "cluster", {})
        t0 = time.time()
        rows, centres = [], {}
        for p in probs:
            key = (id(p.lensmap.raw_tracer), p.lensmap.source_redshift)
            if key not in centres:
                centres[key] = p.lensmap.profile_centres()
            r = sg.score_problem(p, fn, truth["problems"][p.truth_key], centres[key])
            lost_in = [l for l in r["lost"] if not rcj.outside_field(l["position"], p.field)]
            nan_lost = 0
            for l in lost_in:
                y, x = l["position"]
                gy, gx = np.meshgrid(
                    np.linspace(-0.5, 0.5, 21), np.linspace(-0.5, 0.5, 21), indexing="ij"
                )
                P = np.stack([y + gy.ravel(), x + gx.ravel()], 1)
                b = p.lensmap.beta(P)
                nan_lost += int(not np.all(np.isfinite(b)))
            rows.append(
                {
                    "label": p.label,
                    "roots": r["roots"],
                    "lost": len(r["lost"]),
                    "lost_in_field": len(lost_in),
                    "lost_nan_nearby": nan_lost,
                    "spurious": r["spurious"],
                    "duplicates": r["duplicates"],
                    "lost_list": lost_in,
                }
            )
        s = {
            "set": case,
            "solver": solver,
            "config": cfgd,
            "problems": len(rows),
            "oracle_images": sum(r["roots"] for r in rows),
            "lost_in_field": sum(r["lost_in_field"] for r in rows),
            "problems_with_loss": sum(r["lost_in_field"] > 0 for r in rows),
            "lost_nan_nearby": sum(r["lost_nan_nearby"] for r in rows),
            "spurious": sum(r["spurious"] for r in rows),
            "duplicates": sum(r["duplicates"] for r in rows),
            "wall_s": time.time() - t0,
        }
        (OUT / f"library_{case}__{solver}.json").write_text(
            json.dumps({"summary": s, "rows": rows}, indent=1, default=float)
        )
        msg = (
            f"library {case} {solver}: {s['problems']} oracle problems, {s['oracle_images']} images (|mu|>0.1), lost in field "
            f'{s["lost_in_field"]} in {s["problems_with_loss"]} problems (NaN within 0.5": {s["lost_nan_nearby"]}), spurious '
            f"{s['spurious']}, dup {s['duplicates']} ({s['wall_s']:.0f} s)"
        )
        print(msg, flush=True)
        progress(msg)


def partf(case):
    """Part F: NumPy reference with and without the input-rounding term in the ball test, on one tuning set."""
    import bounds as B
    import solver_certified as SC

    probs, truth = rcj.load_set(case)
    scale = rcj.START[probs[0].meta["scale"]]
    t0 = time.time()
    diff = {
        "problems": 0,
        "refused": 0,
        "root_set_differences": 0,
        "unresolved_differences": 0,
        "max_root_shift": 0.0,
        "roots": 0,
        "unresolved_problems_old": 0,
        "unresolved_problems_new": 0,
        "ball_ok_old": 0,
        "ball_ok_new": 0,
    }
    lbc = {}
    for p in probs:
        key = (id(p.lensmap.raw_tracer), p.lensmap.source_redshift)
        if key not in lbc:
            lbc.clear()
            lbc[key] = B.lens_bounds(p.lensmap)
        outs = []
        for flag in (False, True):
            o = SC.solve_certified(
                p.lensmap,
                p.beta,
                p.field,
                SC.CertConfig(scale=scale, mode="full", input_noise=flag),
                lb=lbc[key],
            )
            outs.append(o)
        a, b = outs
        diff["problems"] += 1
        if a.get("refused") or b.get("refused"):
            diff["refused"] += 1
            continue
        ra = np.asarray([r["position"] for r in a["roots"]], float).reshape(-1, 2)
        rb = np.asarray([r["position"] for r in b["roots"]], float).reshape(-1, 2)
        diff["roots"] += len(rb)
        if ra.shape != rb.shape:
            diff["root_set_differences"] += 1
        elif len(ra):
            m = np.hypot(*(ra[:, None] - rb[None]).transpose(2, 0, 1)).min(1).max()
            diff["max_root_shift"] = max(diff["max_root_shift"], float(m))
            diff["root_set_differences"] += int(m > 0)
        ua, ub = len(a.get("unresolved", [])), len(b.get("unresolved", []))
        diff["unresolved_differences"] += int(ua != ub)
        diff["unresolved_problems_old"] += int(ua > 0)
        diff["unresolved_problems_new"] += int(ub > 0)
        diff["ball_ok_old"] += int(a.get("classifier", {}).get("ball_ok", 0))
        diff["ball_ok_new"] += int(b.get("classifier", {}).get("ball_ok", 0))
    diff["wall_s"] = time.time() - t0
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"partf_{case}.json").write_text(json.dumps(diff, indent=1))
    msg = f"part F {case}: NumPy reference without vs with the input-rounding term: {diff}"
    print(msg, flush=True)
    progress(msg)


def set_problems(name):
    """Problems of any set used in phase 6 (wild, ell_*, phase-6 sets) and the start scale."""
    if name in ("ell_wild_smacs_p6", "ell_members_p6", "ell_members_p6b"):
        import cases_phase6 as C6

        return C6.load(name), 2.0
    if name.startswith("ell_"):
        import cases_elliptical as ce

        return ce.load_set_e(name)[0], 2.0
    if name.startswith("wild_"):
        import run_wild as W

        probs = W.problems(name)
        return probs, W.START[probs[0].meta["scale"]]
    probs, _ = rcj.load_set(name)
    return probs, rcj.START[probs[0].meta["scale"]]


def planted(name, cfg, n=300, seed=616, match=1e-6):
    """Independent planted-image check (shares only the deflection code with the solver): per problem (model + its
    distance ratio) up to 8 thetas: uniform in the box; N(0, 2") (galaxy 0.3") round a random profile centre; beside the
    critical curve on a random ray; and the phase-6 targets: INSIDE the core of a random cored candidate (elliptical
    small-core piece / cored spherical dPIE: |x - c| <= core), BESIDE it (1 .. 30 cores), and beside a random zero-core
    centre (1e-3 .. 0.3 b), each chosen among 400 random candidates with 0.1 < |mu| <= 0.3 when one exists (else the
    smallest |mu| > 0.1, recorded as kind + '_above'). beta = beta(theta); the image must be returned within `match`"
    (Newton converges to |F| < 1e-8", so a returned image is within |mu| 1e-8" of the plant). Loss in an unflagged
    solve = SILENT."""
    import test_review_fixes as TR

    probs, scale = set_problems(name)
    rng = np.random.default_rng(seed)
    pick = [
        probs[i] for i in sorted(rng.choice(len(probs), size=min(n, len(probs)), replace=False))
    ]
    fld = probs[0].field
    K, s_stop, opts = rcj.parse_config(cfg)
    cj = SJ.CertifiedJax(
        fld, scale, s_stop=s_stop, K=K, backend="B", tables=SJ.build_tables(), **opts
    )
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
    }
    examples = []
    import bounds as B

    rcj._RATIO.clear()
    t0 = time.time()
    import jax

    for ip, p in enumerate(pick):
        if ip and ip % 20 == 0:  # see run_config: free compiled executables (memory maps)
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
        # phase-6 targets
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
        res = TR.solve(cj, profs, bb, np.full(S, ratio))
        for j, (kind, t) in enumerate(th):
            st["planted"] += 1
            if not (np.isfinite(mu[j]) and abs(mu[j]) > 0.1 and np.abs(t - o).max() <= h):
                continue
            st["bright_in_field"] += 1
            st["mu_0.1_0.3"] += int(abs(mu[j]) <= 0.3)
            kd = st["by_kind"].setdefault(kind, {"bright": 0, "lost": 0, "silent": 0, "flagged": 0})
            kd["bright"] += 1
            im = TR.images(res, j)
            d = np.hypot(*(im - t).T).min() if len(im) else np.inf
            fl = TR.flagged(res, j)
            kd["flagged"] += int(fl)
            st["flagged_solves"] += int(fl)
            if d > max(match, 1e-7 * (1 + abs(mu[j]))):
                st["lost"] += 1
                kd["lost"] += 1
                if not fl:
                    st["silent"] += 1
                    kd["silent"] += 1
                if len(examples) < 30:
                    examples.append(
                        {
                            "label": p.label,
                            "kind": kind,
                            "theta": t.tolist(),
                            "mu": float(mu[j]),
                            "flagged": fl,
                            "nearest_returned": float(d),
                        }
                    )
    st["examples_lost"] = examples
    st["wall_s"] = time.time() - t0
    (OUT / f"planted_{name}__{cfg}.json").write_text(json.dumps(st, indent=1, default=float))
    msg = (
        f"planted {name} {cfg}: {st['problems']} problems, {st['planted']} planted, |mu| > 0.1 in field {st['bright_in_field']} "
        f"({st['mu_0.1_0.3']} with |mu| in (0.1, 0.3]), lost {st['lost']}, SILENT {st['silent']}, in flagged solves "
        f"{st['flagged_solves']}; by kind {json.dumps({k: (v['bright'], v['lost'], v['silent']) for k, v in st['by_kind'].items()})} "
        f"({st['wall_s']:.0f} s)"
    )
    print(msg, flush=True)
    progress(msg)


def _numpy_file(name):
    if name.startswith("wild_"):
        return cs.RESULTS / "phase5" / f"{name}__numpy5.json", OUT / f"{name}__numpy6.json"
    if name in ("ell_cluster_tune", "ell_cluster_unseen", "ell_open_fold", "ell_wild_smacs"):
        return cs.RESULTS / "elliptical" / f"{name}__numpy.json", OUT / f"{name}__numpy6.json"
    return None, OUT / f"{name}__numpy6.json"


def numpy_solve(name, probs, scale, labels, log_every=60):
    """Uncapped NumPy certified solver (field-box lattice, input-rounding term) on the given labels; cached in
    results/phase6/<name>__numpy6.json; earlier phases' stored runs are reused (read-only)."""
    import solver_certified as SC

    old_f, new_f = _numpy_file(name)
    have = json.loads(old_f.read_text()) if (old_f is not None and old_f.exists()) else {}
    mine = json.loads(new_f.read_text()) if new_f.exists() else {}
    have.update(mine)
    todo = [p for p in probs if p.label in labels and p.label not in have]
    progress(f"numpy {name}: {len(labels)} wanted, {len(todo)} to solve (load {load_avg():.1f})")
    cache, t0, last = {}, time.time(), time.time()
    ell = name.startswith("ell_")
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
            new_f.write_text(json.dumps(mine, default=float))
            last = time.time()
    new_f.write_text(json.dumps(mine, default=float))
    progress(f"numpy {name}: solved {len(todo)} in {time.time() - t0:.0f} s")
    return have


def validate(name, cfg, fb_cfg, n_random=60, seed=626):
    """Part C: the frozen configuration unchanged on one set. Oracle score where truth exists; uncapped NumPy on every
    flagged problem, every problem where a phase-6 rule acted (faint discard or cored cut), the phase-5 compared sample
    when stored, and n_random random problems; fallback (fb_cfg) on what is still flagged."""
    OUT.mkdir(parents=True, exist_ok=True)
    rcj._RATIO.clear()
    probs, scale = set_problems(name)
    cj, res, wall, tc = run_config(probs, cfg, scale)
    s = summarise_rows(probs, res, cj.K)
    s.update(set=name, config=cfg, wall_s=wall, load=load_avg())
    # oracle
    truth = None
    try:
        import truth as tr

        truth = tr.load_truth(name if not name.startswith("wild_") else "__none__")
    except Exception:
        truth = None
    scored = [p for p in probs if truth is not None and p.truth_key in truth["problems"]]
    if scored:
        so, rows = rcj.score(name, scored, truth, res, "JAXB_" + cfg)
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
    # NumPy
    if not name.startswith(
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
        want = {l for l in lab if flagged(res[l]) and not res[l]["refused"]}
        acted = [
            l
            for l in lab
            if sum(res[l].get("n_faint_keep_levels") or [0]) > 0
            or sum(res[l].get("n_core_cut_levels") or [0]) > 0
            or (res[l].get("n_faint") or 0) > 0
        ]
        want |= (
            set(rng.choice(acted, size=min(len(acted), n_random), replace=False).tolist())
            if acted
            else set()
        )
        want |= set(rng.choice(lab, size=min(len(lab), n_random), replace=False).tolist())
        old_f, _ = _numpy_file(name)
        if old_f is not None and old_f.exists():
            want |= set(json.loads(old_f.read_text()))
        npr = numpy_solve(name, probs, scale, want)
        sub = [p for p in probs if p.label in want]
        s["vs_numpy"] = vs_numpy(sub, res, npr)
        s["vs_numpy"]["acted_problems"] = len(acted)
        s["vs_numpy"]["acted_compared"] = len(set(acted) & set(npr))
    else:
        npr = None
    # fallback on flagged
    fl = [p for p in probs if flagged(res[p.label]) and not res[p.label]["refused"]]
    if fl:
        rcj._RATIO.clear()
        cjf, resf, wallf, _ = run_config(fl, fb_cfg, scale)
        fb = {"flagged": len(fl), "still_flagged": sum(flagged(resf[p.label]) for p in fl)}
        if scored:
            sf = [p for p in fl if p.truth_key in truth["problems"]]
            if sf:
                so2, _ = rcj.score(name, sf, truth, resf, "JAXB_" + fb_cfg)
                fb.update(
                    oracle_lost=so2["lost_in_field"],
                    oracle_silent=so2["silent_losses"],
                    oracle_spurious=so2["spurious"],
                )
        if npr is not None:
            v = vs_numpy(fl, resf, npr)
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
    msg = f"validate {name} {cfg}: {json.dumps({k: v for k, v in s.items() if k not in ('config',)}, default=float)}"
    print(msg, flush=True)
    progress(msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("set", nargs="?")
    ap.add_argument("--configs", default=P5)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--fallback", default=None)
    a = ap.parse_args()
    cfgs = a.configs.split(",")
    labels = set(a.labels.split(",")) if a.labels else None
    if a.cmd == "ell":
        ell(a.set, cfgs, labels)
    elif a.cmd == "tune":
        tune(a.set, cfgs)
    elif a.cmd == "validate":
        validate(a.set, cfgs[0], a.fallback)
    elif a.cmd == "planted":
        planted(a.set, cfgs[0], a.n)
    elif a.cmd == "partf":
        partf(a.set)
    elif a.cmd == "library":
        library(a.set)
    elif a.cmd == "identity":
        identity()
    else:
        raise SystemExit(a.cmd)


if __name__ == "__main__":
    main()
