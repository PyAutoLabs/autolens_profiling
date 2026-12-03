"""Phase 5 (2026-11-30): re-validation of the existing families with the review fixes (padded step-0 lattice + field-box
contract, traced domain flag, |K|, finding-9 guard), settings otherwise those of phase 4 (nothing tuned).

usage:
  python run_phase5.py grid                 the 18 sets: P5 vs truth, and per-problem changes against the stored phase-4 runs
  python run_phase5.py wild <set>           a wild set with P5 (rows as run_wild.jax_run), flag / peak changes vs phase 4
  python run_phase5.py numpy <set>          uncapped NumPy (field_box lattice) on the phase-4 compared sample + every
                                            P5-flagged problem + every problem the faint class un-flagged
  python run_phase5.py compare <set>        P5 vs that NumPy, ONE-TO-ONE matching at 1e-3" (Hungarian)
  python run_phase5.py planted <set> [--n 300]
                                            planted images on n unflagged problems' models: per model 3 thetas (uniform in
                                            the box; within 2" of a random profile centre; within 2 cells of a random
                                            point of the model's critical curve if one is found), beta = beta(theta)
  python run_phase5.py fallback <set>       two more levels (P5 fallback config) on the flagged problems (grid sets: all)
Results in results/phase5/, milestones in results/_progress_elliptical.md.
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import argparse
import glob
import json
import time

import numpy as np

import cases as cs
import cases_wild as CW
import run_certified_jax as rcj
import run_elliptical as R
import run_wild as W
import solver_certified_jax as SJ

OUT = cs.RESULTS / "phase5"
P4, P5, FB5 = R.P4, R.P5, R.FALLBACK
UNSEEN = (
    "field_edge",
    "galaxy_fresh",
    "galaxy_subhalo_fresh",
    "high_mag_pandora",
    "high_mag_viz",
    "member_size",
    "member_sweep",
    "open_fold_cluster",
    "open_fold_galaxy",
    "simple_fresh",
    "smooth_control",
    "two_plane",
    "viz_cluster_fresh",
)
GRID = rcj.TUNING + UNSEEN
WILD = (
    "wild_galaxy",
    "wild_cluster",
    "wild_pandora",
    "wild_galaxy_p4",
    "wild_cluster_p4",
    "wild_pandora_p4",
)


def flagged(r):
    return bool(r.get("refused") or r.get("overflow") or (r.get("n_unresolved") or 0) > 0)


def grid():
    OUT.mkdir(parents=True, exist_ok=True)
    allrows = {}
    for case in GRID:
        # run_certified_jax._RATIO is keyed by id(tracer): ids of garbage-collected tracers of an earlier case get reused,
        # which gave simple_fresh/prior01 the wrong distance ratio in a first all-sets-in-one-process run (harness bug)
        rcj._RATIO.clear()
        probs, truth = rcj.load_set(case)
        scale = rcj.START[probs[0].meta["scale"]]
        cj, res, wall, tc = R.run_config(probs, P5, scale)
        s, rows = rcj.score(case, probs, truth, res, "JAXB_" + P5)
        for r in rows:
            o = res[r["label"]]
            r["search_overflow"], r["newton_overflow"] = (
                o.get("search_overflow"),
                o.get("newton_overflow"),
            )
        old = {
            r["label"]: r
            for r in json.loads((rcj.OUT / f"{case}__JAXB_{P4}.json").read_text())["problems"]
        }
        fl_new = sum(flagged(r) for r in rows)
        fl_old = sum(flagged(old[r["label"]]) for r in rows)
        changed = [r["label"] for r in rows if flagged(r) != flagged(old[r["label"]])]
        s.update(
            wall_s=wall,
            phase4_flagged=fl_old,
            phase5_flagged=fl_new,
            flag_changes=changed,
            phase4_peak=max(old[r["label"]]["n_pass_max"] or 0 for r in rows),
            search_overflow_problems=sum(bool(r["search_overflow"]) for r in rows),
            lattice_triangles=len(cj.V0_np),
            coverage_points=cj.coverage_points,
        )
        (OUT / f"{case}__JAXB_{P5}.json").write_text(
            json.dumps({"summary": s, "problems": rows}, indent=1, default=float)
        )
        allrows[case] = s
        msg = (
            f"phase5 grid {case}: {s['problems']} problems (refused {s['refused']}, domain {s['domain_refused_problems']}), in-field "
            f"images {s['roots_in_field_accepted_problems']}, lost in field {s['lost_in_field']}, SILENT {s['silent_losses']}, spur "
            f"{s['spurious']}, dup {s['duplicates']}, overflow {s['overflow_problems']} (search {s['search_overflow_problems']} / "
            f"Newton {s['newton_overflow_problems']} / cut {s['cut_overflow_problems']}), unresolved {s['unresolved_problems']}, "
            f"faint {s['faint_problems']}, peak {s['peak_pass_max']} (phase 4 {s['phase4_peak']}), flagged {fl_new} (phase 4 {fl_old}; "
            f"changed {len(changed)}), step-0 triangles {len(cj.V0_np)}"
        )
        print(msg, flush=True)
        R.progress(msg)
    (OUT / "grid_summary.json").write_text(json.dumps(allrows, indent=1, default=float))


def wild(name):
    OUT.mkdir(parents=True, exist_ok=True)
    probs = W.problems(name)
    scale = W.START[probs[0].meta["scale"]]
    cj, res, wall, tc = R.run_config(probs, P5, scale)
    rows = {}
    for p in probs:
        o = res[p.label]
        rows[p.label] = {
            "refused": o["refused"],
            "images": np.asarray(o["images"]).tolist(),
            "overflow": o.get("overflow", False),
            "cut_overflow": o.get("cut_overflow"),
            "n_faint": o.get("n_faint"),
            "n_unresolved_raw": o.get("n_unresolved_raw"),
            "beta": p.beta.tolist(),
            "search_overflow": o.get("search_overflow"),
            "newton_overflow": o.get("newton_overflow"),
            "n_unresolved": o.get("n_unresolved", 0),
            "n_pass_max": o.get("n_pass_max", 0),
        }
    (OUT / f"{name}__{P5}.json").write_text(
        json.dumps({"set": name, "cfg": P5, "wall_s": wall, "rows": rows}, default=float)
    )
    old = W.load_jax(name, P4)
    fl5 = {k for k, r in rows.items() if flagged(r)}
    fl4 = {k for k, r in old.items() if flagged(r)}
    pk5 = max(r["n_pass_max"] for r in rows.values())
    pk4 = max(r["n_pass_max"] for r in old.values() if not r["refused"])
    msg = (
        f"phase5 wild {name}: {len(rows)} problems, refused {sum(r['refused'] for r in rows.values())}, overflow "
        f"{sum(bool(r['overflow']) for r in rows.values())} (search {sum(bool(r['search_overflow']) for r in rows.values())}, "
        f"Newton {sum(bool(r['newton_overflow']) for r in rows.values())}, cut {sum(bool(r['cut_overflow']) for r in rows.values())}), "
        f"unresolved {sum(r['n_unresolved'] > 0 for r in rows.values())}, faint problems {sum((r['n_faint'] or 0) > 0 for r in rows.values())}, "
        f"flagged {len(fl5)} ({100 * len(fl5) / len(rows):.1f} %; phase 4 {len(fl4)}; newly flagged {len(fl5 - fl4)}, cleared {len(fl4 - fl5)}), "
        f"peak kept {pk5} (phase 4 {pk4}) ({wall:.0f} s)"
    )
    print(msg, flush=True)
    R.progress(msg)


def _np_file(name):
    return OUT / f"{name}__numpy5.json"


def numpy_run(name):
    import bounds as B
    import solver_certified as SC
    import run_phase4 as P4R

    probs = {p.label: p for p in W.problems(name)}
    rows = json.loads((OUT / f"{name}__{P5}.json").read_text())["rows"]
    base = set(P4R.numpy_results(name))  # the phase-4 compared sample
    fl = {k for k, r in rows.items() if flagged(r)}
    faint_cleared = {k for k, r in rows.items() if not flagged(r) and (r.get("n_faint") or 0) > 0}
    sample = [l for l in probs if l in (base | fl | faint_cleared)]
    have = json.loads(_np_file(name).read_text()) if _np_file(name).exists() else {}
    todo = [l for l in sample if l not in have]
    R.progress(
        f"phase5 numpy {name}: start, sample {len(sample)} (phase-4 sample {len(base)}, P5-flagged {len(fl)}, faint-cleared "
        f"{len(faint_cleared)}), {len(todo)} to solve"
    )
    lb_cache, t0, last = {}, time.time(), time.time()
    scale = W.START[next(iter(probs.values())).meta["scale"]]
    for lab in todo:
        p = probs[lab]
        key = (id(p.lensmap.raw_tracer), p.lensmap.source_redshift)
        if key not in lb_cache:
            lb_cache.clear()
            lb_cache[key] = B.lens_bounds(p.lensmap)
        t1 = time.time()
        o = SC.solve_certified(
            p.lensmap, p.beta, p.field, SC.CertConfig(scale=scale, mode="full"), lb=lb_cache[key]
        )
        have[lab] = {
            "refused": bool(o.get("refused")),
            "roots": o.get("roots", []),
            "n_unresolved": len(o.get("unresolved", [])),
            "peak_kept": o.get("peak_kept"),
            "wall_s": time.time() - t1,
        }
        if time.time() - last > 60:
            _np_file(name).write_text(json.dumps(have, default=float))
            last = time.time()
    _np_file(name).write_text(json.dumps(have, default=float))
    R.progress(f"phase5 numpy {name}: {len(sample)} solved ({time.time() - t0:.0f} s)")


def _one_to_one(A, Bp, tol):
    """Hungarian matching of points A to Bp within tol: returns matched index pairs."""
    from scipy.optimize import linear_sum_assignment

    if not len(A) or not len(Bp):
        return []
    D = np.hypot(*(A[:, None] - Bp[None]).transpose(2, 0, 1))
    C = np.where(D <= tol, D, 1e6)
    r, c = linear_sum_assignment(C)
    return [(i, j) for i, j in zip(r, c) if D[i, j] <= tol]


def compare(name):
    probs = {p.label: p for p in W.problems(name)}
    rows = json.loads((OUT / f"{name}__{P5}.json").read_text())["rows"]
    npr = json.loads(_np_file(name).read_text())
    tot = {
        "problems": 0,
        "numpy_roots": 0,
        "lost": 0,
        "silent": 0,
        "extra": 0,
        "numpy_unresolved": 0,
        "unflagged_compared": 0,
        "faint_cleared_compared": 0,
    }
    ex = []
    for lab, n in npr.items():
        j = rows[lab]
        if n["refused"] or j["refused"]:
            continue
        p = probs[lab]
        o, h = np.asarray(p.field["origin"], float), 0.5 * p.field["size"]
        R_ = np.asarray(
            [
                r["position"]
                for r in n["roots"]
                if abs(r["mu"]) > 0.1 and np.abs(np.asarray(r["position"]) - o).max() <= h
            ],
            float,
        ).reshape(-1, 2)
        I = np.asarray(j["images"], float).reshape(-1, 2)
        Nall = np.asarray([r["position"] for r in n["roots"]], float).reshape(-1, 2)
        m = _one_to_one(R_, I, W.MATCH)
        lost = len(R_) - len(m)
        extra = sum(
            1 for im in I if (np.hypot(*(Nall - im).T).min() if len(Nall) else np.inf) > W.MATCH
        )
        fl = flagged(j)
        tot["problems"] += 1
        tot["unflagged_compared"] += int(not fl)
        tot["faint_cleared_compared"] += int(not fl and (j.get("n_faint") or 0) > 0)
        tot["numpy_roots"] += len(R_)
        tot["lost"] += lost
        tot["silent"] += lost if not fl else 0
        tot["extra"] += extra
        tot["numpy_unresolved"] += int(n["n_unresolved"] > 0)
        if lost or extra:
            ex.append({"label": lab, "lost": lost, "extra": extra, "flagged": fl})
    (OUT / f"{name}__compare5.json").write_text(
        json.dumps({"summary": tot, "examples": ex}, indent=1)
    )
    msg = (
        f'phase5 compare {name} vs uncapped NumPy (field-box lattice, one-to-one 1e-3"): {tot["problems"]} problems '
        f"({tot['unflagged_compared']} unflagged, {tot['faint_cleared_compared']} un-flagged by the faint class), {tot['numpy_roots']} "
        f"NumPy images, lost {tot['lost']}, SILENT {tot['silent']}, extra {tot['extra']}, NumPy unresolved {tot['numpy_unresolved']}"
    )
    print(msg, flush=True)
    R.progress(msg)


def planted(name, n=300, seed=515):
    import bounds as B
    import jax
    import jax.numpy as jnp
    from test_review_fixes import solver, solve, beta_det, params_of, images

    probs = W.problems(name)
    rows = json.loads((OUT / f"{name}__{P5}.json").read_text())["rows"]
    unfl = [p for p in probs if not flagged(rows[p.label])]
    rng = np.random.default_rng(seed)
    pick = [unfl[i] for i in sorted(rng.choice(len(unfl), size=min(n, len(unfl)), replace=False))]
    fld = probs[0].field
    scale = W.START[probs[0].meta["scale"]]
    cj = solver(fld, scale, P5)
    o, h = np.asarray(fld["origin"], float), 0.5 * fld["size"]
    st = {
        "problems": len(pick),
        "planted": 0,
        "bright_in_field": 0,
        "lost": 0,
        "silent": 0,
        "by_kind": {},
    }
    examples = []
    for p in pick:
        profs = [q for q, _ in B.mass_profiles(p.lensmap)]
        ratio = rcj.ratio_of(p.lensmap)[0]
        params = params_of(profs)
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
        # near the critical curve: random direction from the first centre, bisect det A along the ray
        if len(cents):
            c = cents[0]
            u = rng.normal(size=2)
            u /= np.hypot(*u)
            rr = np.linspace(0.01, h, 400) * (1.0 if scale > 1 else 1.0)
            P = c + rr[:, None] * u
            _, det = beta_det(params, jnp.asarray(P), jnp.asarray(np.full(len(P), ratio)))
            det = np.asarray(det)
            k = np.nonzero(np.sign(det[1:]) != np.sign(det[:-1]))[0]
            if len(k):
                i = k[rng.integers(len(k))]
                th.append(("near_critical", P[i] + rng.normal(0, 1.0, 2) * 0.5 * (rr[1] - rr[0])))
        T = np.array([t for _, t in th])
        b, det = [
            np.asarray(v)
            for v in beta_det(params, jnp.asarray(T), jnp.asarray(np.full(len(T), ratio)))
        ]
        mu = 1.0 / det
        pad = 4 - len(T)
        bb = np.concatenate([b, np.repeat(b[:1], pad, 0)]) if pad > 0 else b
        res = solve(cj, profs, bb, np.full(len(bb), ratio))
        for j, (kind, t) in enumerate(th):
            st["planted"] += 1
            if not (np.isfinite(mu[j]) and abs(mu[j]) > 0.1 and np.abs(t - o).max() <= h):
                continue
            st["bright_in_field"] += 1
            kd = st["by_kind"].setdefault(kind, {"bright": 0, "lost": 0, "silent": 0})
            kd["bright"] += 1
            im = images(res, j)
            d = np.hypot(*(im - t).T).min() if len(im) else np.inf
            fl = (
                bool(res["overflow"][j])
                or int(res["n_unresolved"][j]) > 0
                or bool(res["refused"][j])
            )
            if d > 0.01:
                st["lost"] += 1
                kd["lost"] += 1
                if not fl:
                    st["silent"] += 1
                    kd["silent"] += 1
                    examples.append(
                        {"label": p.label, "kind": kind, "theta": t.tolist(), "mu": float(mu[j])}
                    )
    st["examples_silent"] = examples[:20]
    (OUT / f"{name}__planted5.json").write_text(json.dumps(st, indent=1, default=float))
    msg = (
        f"phase5 planted {name}: {st['problems']} unflagged problems' models, {st['planted']} planted, |mu|>0.1 in field "
        f"{st['bright_in_field']}, lost {st['lost']}, SILENT {st['silent']}; by kind {st['by_kind']}"
    )
    print(msg, flush=True)
    R.progress(msg)


def fallback(name):
    """Grid: every P5-flagged problem of the 18 sets (scored against truth); wild: against NumPy where available."""
    if name == "grid":
        tot = {"flagged": 0, "cleared": 0, "lost_in_field": 0, "silent": 0, "spurious": 0}
        for case in GRID:
            rows = json.loads((OUT / f"{case}__JAXB_{P5}.json").read_text())["problems"]
            labels = {r["label"] for r in rows if flagged(r) and not r["refused"]}
            if not labels:
                continue
            probs, truth = rcj.load_set(case)
            probs = [p for p in probs if p.label in labels]
            cj, res, wall, _ = R.run_config(probs, FB5, rcj.START[probs[0].meta["scale"]])
            s, rws = rcj.score(case, probs, truth, res, "JAXB_" + FB5)
            tot["flagged"] += len(probs)
            tot["cleared"] += sum(not flagged(r) for r in rws)
            for k in ("lost_in_field", "spurious"):
                tot[k] += s[k]
            tot["silent"] += s["silent_losses"]
        R.progress(f"phase5 fallback grid ({FB5}): {tot}")
        print(tot)
        return
    probs = [p for p in W.problems(name)]
    rows = json.loads((OUT / f"{name}__{P5}.json").read_text())["rows"]
    lab = {k for k, r in rows.items() if flagged(r) and not r["refused"]}
    sub = [p for p in probs if p.label in lab]
    if not sub:
        R.progress(f"phase5 fallback {name}: nothing flagged")
        return
    cj, res, wall, _ = R.run_config(sub, FB5, W.START[sub[0].meta["scale"]])
    npr = json.loads(_np_file(name).read_text()) if _np_file(name).exists() else {}
    cleared = lost = silent = extra = 0
    for p in sub:
        o = res[p.label]
        fl = flagged(o)
        cleared += int(not fl)
        n = npr.get(p.label)
        if n is None or n["refused"]:
            continue
        oo, h = np.asarray(p.field["origin"], float), 0.5 * p.field["size"]
        R_ = np.asarray(
            [
                r["position"]
                for r in n["roots"]
                if abs(r["mu"]) > 0.1 and np.abs(np.asarray(r["position"]) - oo).max() <= h
            ],
            float,
        ).reshape(-1, 2)
        I = np.asarray(o["images"], float).reshape(-1, 2)
        m = _one_to_one(R_, I, W.MATCH)
        lost += len(R_) - len(m)
        silent += (len(R_) - len(m)) if not fl else 0
    R.progress(
        f"phase5 fallback {name} ({FB5}): flagged {len(sub)}, cleared {cleared}, lost vs NumPy {lost}, SILENT {silent}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("set", nargs="?")
    ap.add_argument("--n", type=int, default=300)
    a = ap.parse_args()
    {
        "grid": lambda: grid(),
        "wild": lambda: wild(a.set),
        "numpy": lambda: numpy_run(a.set),
        "compare": lambda: compare(a.set),
        "planted": lambda: planted(a.set, a.n),
        "fallback": lambda: fallback(a.set),
    }[a.cmd]()


if __name__ == "__main__":
    main()
