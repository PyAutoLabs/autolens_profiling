"""Set runners for the elliptical-dPIE validation (dispatched from run_elliptical.py; results in results/elliptical/).

jax <set>       the UNCHANGED phase-4 configuration (run_elliptical.P4) on the set, scored against the oracle truth
                (run_certified_jax.score: one-to-one at 0.01", oracle roots |mu| > 0.1).
numpy <set>     the uncapped NumPy certified solver (solver_certified, mode full, start 2", stop 0.001", no cap) on
                the set's stable-form tracer (bounds_elliptical.stable_lensmap / lens_bounds_e); --n limits the
                count (first n problems in set order, plus every JAX-flagged problem).
compare <set>   oracle vs NumPy (every disagreement listed), JAX vs NumPy (lost, silent, extra) -> <set>__compare.json
fallback <set>  run_elliptical.FALLBACK on the problems the phase-4 config flagged, scored against oracle and NumPy.
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import json
import time

import numpy as np

import cases_elliptical as ce
import run_certified_jax as rcj
import run_elliptical as R

MATCH_NP = 1e-3  # NumPy vs oracle / JAX matching radius (as run_phase4 / run_wild)


def _jax_path(case, cfg):
    return R.OUT / f"{case}__JAXB_{cfg}.json"


def _np_path(case):
    return R.OUT / f"{case}__numpy.json"


def in_field(pos, field_):
    return not rcj.outside_field(pos, field_)


def flagged(row):
    return bool(row.get("refused") or row.get("overflow") or (row.get("n_unresolved") or 0) > 0)


def run_jax(case, cfg=None, labels=None):
    cfg = cfg or R.P5
    probs, truth = ce.load_set_e(case)
    if labels is not None:
        probs = [p for p in probs if p.label in labels]
    R.progress(f"jax {case} {cfg}: start ({len(probs)} problems, load {R.load_avg():.1f})")
    cj, res, wall, tc = R.run_config(probs, cfg, 2.0)
    all_res = res
    scored = [
        p for p in probs if p.truth_key in truth["problems"]
    ]  # ell_wild_smacs: oracle on a subset
    s, rows = rcj.score(case, scored, truth, res, "JAXB_" + cfg)
    unscored = [
        {
            "label": p.label,
            "images": np.asarray(res[p.label]["images"]).tolist(),
            "refused": res[p.label]["refused"],
            "overflow": res[p.label].get("overflow"),
            "n_unresolved": res[p.label].get("n_unresolved"),
            "n_faint": res[p.label].get("n_faint"),
            "n_pass_max": res[p.label].get("n_pass_max"),
            "cut_overflow": res[p.label].get("cut_overflow"),
            "search_overflow": res[p.label].get("search_overflow"),
            "newton_overflow": res[p.label].get("newton_overflow"),
            "no_oracle": True,
        }
        for p in probs
        if p.truth_key not in truth["problems"]
    ]
    for r in rows:
        o = res[r["label"]]
        r["newton_overflow"], r["search_overflow"] = (
            o.get("newton_overflow"),
            o.get("search_overflow"),
        )
    s.update(
        wall_s=wall,
        compile_first_call_s=list(tc.values()),
        load_avg=R.load_avg(),
        search_overflow_problems=sum(bool(r.get("search_overflow")) for r in rows),
        images_returned=sum(len(r["images"]) for r in rows),
        faint_cells=sum(r.get("n_faint") or 0 for r in rows),
    )
    R.OUT.mkdir(parents=True, exist_ok=True)
    tag = "" if labels is None else "_flagged"
    s["problems_without_oracle"] = len(unscored)
    s["flagged_all"] = sum(flagged(r) for r in rows + unscored)
    s["peak_all"] = max([r.get("n_pass_max") or 0 for r in rows + unscored] or [0])
    _jax_path(case, cfg + tag).write_text(
        json.dumps({"summary": s, "problems": rows + unscored}, indent=1, default=float)
    )
    msg = (
        f"jax {case} {cfg}{tag}: problems {s['problems']} (refused {s['refused']}), oracle images {s['roots_accepted_problems']}, "
        f"lost in field {s['lost_in_field']} (outside {s['lost_outside_field']}), SILENT {s['silent_losses']}, spurious "
        f"{s['spurious']}, duplicates {s['duplicates']}, overflow {s['overflow_problems']} (search {s['search_overflow_problems']}, "
        f"Newton {s['newton_overflow_problems']}, cut {s['cut_overflow_problems']}), unresolved {s['unresolved_problems']}, "
        f"proven-faint problems {s['faint_problems']}, peak kept {s['peak_pass_max']} ({wall:.0f} s)"
    )
    print(msg, flush=True)
    R.progress(msg)
    return s, rows


def run_numpy(case, n=None):
    import solver_certified as SC
    import bounds_elliptical as BE

    probs, truth = ce.load_set_e(case, allow_missing=True)  # betas frozen in <case>__sources.json
    sel = probs if n is None else probs[:n]
    jf = _jax_path(case, R.P5)
    if n is not None and jf.exists():
        fl = {r["label"] for r in json.loads(jf.read_text())["problems"] if flagged(r)}
        sel = sel + [p for p in probs[n:] if p.label in fl]
    have = json.loads(_np_path(case).read_text()) if _np_path(case).exists() else {}
    todo = [p for p in sel if p.label not in have]
    R.progress(
        f"numpy {case}: start, {len(todo)} to solve ({len(have)} cached), load {R.load_avg():.1f}"
    )
    cache, t0, last = {}, time.time(), time.time()
    for i, p in enumerate(todo):
        key = (id(p.lensmap.raw_tracer), p.lensmap.source_redshift)
        if key not in cache:
            cache.clear()
            lm_s = BE.stable_lensmap(p.lensmap)
            cache[key] = (lm_s, BE.lens_bounds_e(lm_s))
        lm_s, lb = cache[key]
        t1 = time.time()
        o = SC.solve_certified(lm_s, p.beta, p.field, SC.CertConfig(scale=2.0, mode="full"), lb=lb)
        have[p.label] = {
            "refused": bool(o.get("refused")),
            "flags": {k: v for k, v in o["flags"].items() if k != "overflow_at_cap"},
            "roots": o.get("roots", []),
            "n_unresolved": len(o.get("unresolved", [])),
            "unresolved": [
                {
                    k: u[k]
                    for k in ("centroid", "n_leftover_descendants", "dist_nearest_zero_core_centre")
                }
                for u in o.get("unresolved", [])
            ],
            "peak_kept": o.get("peak_kept"),
            "evals": int(sum(o["counts"].values())),
            "wall_s": time.time() - t1,
            "missing": o.get("missing"),
        }
        if time.time() - last > 60:
            _np_path(case).write_text(json.dumps(have, default=float))
            last = time.time()
            print(f"  numpy {case}: {i + 1}/{len(todo)} ({time.time() - t0:.0f} s)", flush=True)
    R.OUT.mkdir(parents=True, exist_ok=True)
    _np_path(case).write_text(json.dumps(have, default=float))
    nu = sum(1 for p in sel if have[p.label]["n_unresolved"] > 0)
    nref = sum(1 for p in sel if have[p.label]["refused"])
    msg = f"numpy {case}: {len(sel)} problems solved uncapped (refused {nref}, unresolved {nu}) ({time.time() - t0:.0f} s)"
    print(msg, flush=True)
    R.progress(msg)


def _np_roots(rec, field_, mu=0.1):
    return [r for r in rec["roots"] if abs(r["mu"]) > mu and in_field(r["position"], field_)]


def compare(case, cfg=None):
    cfg = cfg or R.P5
    probs, truth = ce.load_set_e(case)
    npr = json.loads(_np_path(case).read_text()) if _np_path(case).exists() else {}
    jr = (
        {r["label"]: r for r in json.loads(_jax_path(case, cfg).read_text())["problems"]}
        if _jax_path(case, cfg).exists()
        else {}
    )
    rows, dis = [], []
    for p in probs:
        n = npr.get(p.label)
        if n is None or n["refused"]:
            continue
        t = truth["problems"].get(p.truth_key, {"roots": [], "stable": None, "no_oracle": True})
        orc = [
            r
            for r in t["roots"]
            if r["accepted"] and abs(r["magnification"]) > 0.1 and in_field(r["position"], p.field)
        ]
        orc_all = [r for r in t["roots"] if in_field(r["position"], p.field)]
        has_oracle = not t.get("no_oracle")
        nroots = _np_roots(n, p.field)
        npos_all = np.asarray([r["position"] for r in n["roots"]], float).reshape(-1, 2)
        opos_all = np.asarray([r["position"] for r in orc_all], float).reshape(-1, 2)
        o_not_np = (
            []
            if not has_oracle
            else [
                r
                for r in orc
                if (np.hypot(*(npos_all - r["position"]).T).min() if len(npos_all) else np.inf)
                > MATCH_NP
            ]
        )
        np_not_o = (
            []
            if not has_oracle
            else [
                r
                for r in nroots
                if (np.hypot(*(opos_all - r["position"]).T).min() if len(opos_all) else np.inf)
                > MATCH_NP
            ]
        )
        for r in o_not_np:
            dis.append(
                {
                    "label": p.label,
                    "kind": "oracle root not in NumPy",
                    "position": r["position"],
                    "mu": r["magnification"],
                    "numpy_unresolved": n["n_unresolved"],
                    "oracle_stable": t["stable"],
                }
            )
        for r in np_not_o:
            dis.append(
                {
                    "label": p.label,
                    "kind": "NumPy root not in oracle",
                    "position": r["position"],
                    "mu": r["mu"],
                    "oracle_stable": t["stable"],
                    "oracle_unaccepted_nearby": [
                        q["position"]
                        for q in t["roots"]
                        if not q["accepted"]
                        and np.hypot(*(np.asarray(q["position"]) - r["position"])) < MATCH_NP
                    ],
                }
            )
        j = jr.get(p.label)
        row = {
            "label": p.label,
            "has_oracle": has_oracle,
            "oracle_roots": len(orc),
            "numpy_roots": len(nroots),
            "numpy_unresolved": n["n_unresolved"],
            "oracle_not_numpy": len(o_not_np),
            "numpy_not_oracle": len(np_not_o),
        }
        if j is not None and not j.get("refused"):
            imgs = np.asarray(j.get("images", []), float).reshape(-1, 2)
            lost = [
                r
                for r in nroots
                if (np.hypot(*(imgs - r["position"]).T).min() if len(imgs) else np.inf) > MATCH_NP
            ]
            extra = [
                im.tolist()
                for im in imgs
                if (np.hypot(*(npos_all - im).T).min() if len(npos_all) else np.inf) > MATCH_NP
            ]
            row.update(
                jax_lost_vs_numpy=len(lost),
                jax_silent_vs_numpy=0 if flagged(j) else len(lost),
                jax_extra_vs_numpy=len(extra),
                jax_flagged=flagged(j),
                lost_list=[{"position": r["position"], "mu": r["mu"]} for r in lost],
                extra_list=extra,
            )
        rows.append(row)
    s = {
        "set": case,
        "compared": len(rows),
        "oracle_roots": sum(r["oracle_roots"] for r in rows),
        "numpy_roots": sum(r["numpy_roots"] for r in rows),
        "numpy_unresolved_problems": sum(r["numpy_unresolved"] > 0 for r in rows),
        "oracle_not_numpy": sum(r["oracle_not_numpy"] for r in rows),
        "numpy_not_oracle": sum(r["numpy_not_oracle"] for r in rows),
        "jax_lost_vs_numpy": sum(r.get("jax_lost_vs_numpy", 0) for r in rows),
        "jax_silent_vs_numpy": sum(r.get("jax_silent_vs_numpy", 0) for r in rows),
        "jax_extra_vs_numpy": sum(r.get("jax_extra_vs_numpy", 0) for r in rows),
    }
    (R.OUT / f"{case}__compare.json").write_text(
        json.dumps({"summary": s, "disagreements": dis, "rows": rows}, indent=1, default=float)
    )
    msg = (
        f"compare {case}: {s['compared']} problems; oracle {s['oracle_roots']} vs NumPy {s['numpy_roots']} roots (|mu| > 0.1, in field): "
        f"oracle-not-NumPy {s['oracle_not_numpy']}, NumPy-not-oracle {s['numpy_not_oracle']}, NumPy unresolved "
        f"{s['numpy_unresolved_problems']}; JAX vs NumPy: lost {s['jax_lost_vs_numpy']}, SILENT {s['jax_silent_vs_numpy']}, "
        f"extra {s['jax_extra_vs_numpy']}"
    )
    print(msg, flush=True)
    for d in dis[:40]:
        print("   ", d, flush=True)
    R.progress(msg)
    return s, dis


def fallback(case):
    jr = json.loads(_jax_path(case, R.P5).read_text())["problems"]
    labels = {r["label"] for r in jr if flagged(r)}
    if not labels:
        R.progress(f"fallback {case}: nothing flagged")
        print("nothing flagged")
        return
    s, rows = run_jax(case, R.FALLBACK, labels=labels)
    R.progress(
        f"fallback {case}: {len(labels)} flagged -> still flagged {sum(flagged(r) for r in rows)}, lost in field "
        f"{s['lost_in_field']}, silent {s['silent_losses']}, spurious {s['spurious']}"
    )


def dispatch(a):
    if a.cmd == "jax":
        run_jax(a.set, a.config)
    elif a.cmd == "numpy":
        run_numpy(a.set, a.n)
    elif a.cmd == "compare":
        compare(a.set)
    elif a.cmd == "fallback":
        fallback(a.set)
    else:
        raise SystemExit(f"unknown command {a.cmd}")
