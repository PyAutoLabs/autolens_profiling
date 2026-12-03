"""Oracle truth per problem, cached in results/truth/<case>.json.

usage: python truth.py <case> [--n N] [--h H] [--only LABEL_SUBSTRING]

Truth is ``_oracle.solve`` (autolens_profiling, dense lattice + Newton + h/2 stability pass),
never the triangle solver. Problems already in the cache (same truth key, box and h) are
skipped. Problems sharing a tracer share one ``LensEquation`` (its lattice cache covers every
source plane of that tracer), so the lattice is traced once per tracer.

Unstable sources (h and h/2 disagree) are kept and flagged (``stable: false``); their roots
carry the oracle's own ``accepted`` flag (a root only in the h/2 pass is not accepted).

For ``simple``, roots are cross-checked against the October sweep's saved oracle roots (same
draw vectors and betas) and the result is stored under ``crosscheck``.
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import argparse
import json
import time
from collections import defaultdict

import numpy as np

import cases as cs
import _oracle

TRUTH_DIR = cs.RESULTS / "truth"


def truth_path(case):
    return TRUTH_DIR / f"{case}.json"


# Phase 3 (2026-11-29): problem freezing. Source positions are regenerated from the shared PyAutoGalaxy
# checkout, which other sessions change (10:19 and 11:21 on 2026-11-29: the #769 / #771 mass-profile centre
# fixes rewrote dPIE and shear deflections). The open-fold builders amplify the round-off differences
# through the critical-curve finder (finite-difference det A + Newton): up to 1.9e-7" on open_fold_cluster.
# The truth file is the problem definition: every loader takes beta from it, and refuses (raises) when
# the regenerated problem set differs from the truth's or a regenerated beta is further than FREEZE_TOL
# from the truth beta (a different problem, not round-off).
FREEZE_TOL = 1e-6  # arcsec; observed library drift 1.9e-7" (open_fold_cluster), 6e-10" elsewhere
EXACT_TOL = 1e-9


class ProblemSetMismatch(RuntimeError):
    pass


def freeze_sources(case, probs, truth, allow_missing=False, log=print):
    """Replace each problem's beta by the truth file's beta (in place) and return the problems.

    Raises ProblemSetMismatch when a regenerated problem has no truth entry (unless allow_missing), when a
    truth entry was not regenerated, or when |beta_regen - beta_truth| > FREEZE_TOL for any problem."""
    tp = truth["problems"]
    keys = [p.truth_key for p in probs]
    missing = [k for k in keys if k not in tp]
    not_regen = sorted(set(tp) - set(keys))
    devs = {}
    for p in probs:
        if p.truth_key in tp:
            bt = np.asarray(tp[p.truth_key]["beta"], float)
            devs[p.label] = float(np.abs(bt - p.beta).max())
    far = sorted((v, k) for k, v in devs.items() if v > FREEZE_TOL)
    n_inexact = sum(v > EXACT_TOL for v in devs.values())
    msg = (
        f"[freeze] {case}: {len(probs)} regenerated, {len(devs)} in truth, {len(missing)} without truth, "
        f"{len(not_regen)} truth entries not regenerated; max |beta_regen - beta_truth| "
        f'{max(devs.values()) if devs else float("nan"):.2e}" ({n_inexact} above {EXACT_TOL:g}", '
        f'{len(far)} above {FREEZE_TOL:g}"); using the truth betas'
    )
    log(msg)
    if far or not_regen or (missing and not allow_missing):
        bar = "!" * 100
        raise ProblemSetMismatch(
            f"\n{bar}\n{msg}\n  far: {far[:3]}\n  without truth: {missing[:3]}\n"
            f"  not regenerated: {not_regen[:3]}\nREFUSING to run on a different problem set.\n{bar}"
        )
    out = []
    for p in probs:
        if p.truth_key in tp:
            p.meta["beta_regen_dev"] = devs[p.label]
            p.beta = np.asarray(tp[p.truth_key]["beta"], float)
            out.append(p)
    return out


def load_truth(case) -> dict:
    p = truth_path(case)
    if p.exists():
        return json.loads(p.read_text())
    return {"case": case, "oracle_parameters": _oracle.PARAMETERS, "problems": {}}


def save_truth(case, data):
    TRUTH_DIR.mkdir(parents=True, exist_ok=True)
    tmp = truth_path(case).with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    tmp.replace(truth_path(case))


def _record(problem, res, wall):
    roots = [
        {
            "position": r["position"],
            "magnification": r["magnification"],
            "parity": r["parity"],
            "residual": r["residual"],
            "accepted": r["accepted"],
            "stable": r["stable"],
        }
        for r in res["roots"]
    ]
    st = res["stability"]
    return {
        "label": problem.label,
        "beta": [float(x) for x in problem.beta],
        "redshift": problem.lensmap.source_redshift,
        "plane_index": problem.lensmap.plane_index,
        "box": list(problem.oracle["box"]),
        "h": problem.oracle["h"],
        "field": {"origin": list(problem.field["origin"]), "size": problem.field["size"]},
        "roots": roots,
        "n_accepted": res["n_accepted"],
        "stable": st["stable"],
        "stability": {
            k: st[k]
            for k in ("n_coarse", "n_fine", "max_shift", "only_in_coarse", "only_in_fine")
            if k in st
        },
        "wall_s": wall,
        "oracle_wall_s": res["wall_s"],
        "lattice_points": {k: v["lattice_points"] for k, v in res["search"].items()},
        "refine_boxes": {k: v["refine_boxes"] for k, v in res["search"].items()},
        "meta": {k: v for k, v in problem.meta.items() if k != "vector"},
    }


def compute(case, problems, log=print):
    data = load_truth(case)
    todo = []
    for p in problems:
        old = data["problems"].get(p.truth_key)
        if old and list(old["box"]) == list(p.oracle["box"]) and old["h"] == p.oracle["h"]:
            continue
        todo.append(p)
    log(
        f"truth {case}: {len(problems)} problems, {len(problems) - len(todo)} cached, {len(todo)} to compute"
    )
    groups = defaultdict(list)
    for p in todo:
        groups[id(p.lensmap.raw_tracer)].append(p)
    last_save = time.time()
    for g in groups.values():
        tracer = g[0].lensmap.raw_tracer
        planes = sorted({p.lensmap.plane_index for p in g})
        eq = _oracle.LensEquation(tracer, planes=planes)
        for p in g:
            t0 = time.perf_counter()
            res = _oracle.solve(
                eq,
                p.lensmap.plane_index,
                np.asarray(p.beta, float),
                tuple(p.oracle["box"]),
                float(p.oracle["h"]),
            )
            rec = _record(p, res, time.perf_counter() - t0)
            data["problems"][p.truth_key] = rec
            mus = sorted(
                (abs(r["magnification"]) for r in rec["roots"] if r["accepted"]), reverse=True
            )
            log(
                f"  {p.label:<34} roots {rec['n_accepted']:2d} stable {rec['stable']} "
                f"|mu| min {min(mus) if mus else float('nan'):.3g} ({rec['wall_s']:.1f} s)"
            )
            if time.time() - last_save > 30:
                save_truth(case, data)
                last_save = time.time()
        eq.clear_cache()
    if case == "simple":
        data["crosscheck"] = crosscheck_simple(problems, data)
        log(f"  cross-check vs October sweep: {data['crosscheck']['summary']}")
    data["oracle_parameters"] = _oracle.PARAMETERS
    save_truth(case, data)
    return data


def crosscheck_simple(problems, data, tol=1e-6):
    inp = cs._sweep_inputs()
    n_prior = sum(1 for s in inp["set_per_draw"] if s == "prior")
    rows, worst, n_cmp, n_mismatch = [], 0.0, 0, 0
    for p in problems:
        tag = p.meta["draw"]
        k = 0 if p.meta["source"] == "point_0" else 1
        if tag == "truth":
            i = 0
        elif tag.startswith("prior"):
            i = int(tag[5:])
        else:
            i = n_prior + int(tag[6:])
        if i >= len(inp["per_draw"]):
            continue
        vec_diff = float(np.abs(np.asarray(p.meta["vector"]) - np.asarray(inp["vectors"][i])).max())
        beta_diff = float(
            np.abs(np.asarray(p.beta) - np.asarray(inp["per_draw"][i]["betas"][k])).max()
        )
        ours = np.asarray(
            [r["position"] for r in data["problems"][p.truth_key]["roots"] if r["accepted"]]
        ).reshape(-1, 2)
        theirs = np.asarray(
            [r["position"] for r in inp["per_draw"][i]["roots"][k] if r["accepted"]]
        ).reshape(-1, 2)
        pairs, ua, ub = _oracle._match(ours, theirs)
        d = max((x for *_, x in pairs), default=0.0)
        ok = not ua and not ub and d < tol and vec_diff < 1e-9 and beta_diff < 1e-9
        n_cmp += 1
        n_mismatch += not ok
        worst = max(worst, d)
        rows.append(
            {
                "label": p.label,
                "sweep_index": i,
                "vector_diff": vec_diff,
                "beta_diff": beta_diff,
                "n_ours": len(ours),
                "n_sweep": len(theirs),
                "max_shift": d,
                "match": bool(ok),
            }
        )
    return {
        "tolerance": tol,
        "rows": rows,
        "summary": f"{n_cmp - n_mismatch}/{n_cmp} problems match (max root shift {worst:.2e})",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--h", type=float, default=None, help="pandora oracle h")
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    n = cs.DEFAULT_COUNTS[a.case] if a.n is None else a.n
    opts = {"oracle_h": a.h} if (a.case == "pandora" and a.h) else {}
    probs = cs.get_problems(a.case, n=n, **opts)
    if a.only:
        probs = [p for p in probs if a.only in p.label]
    t0 = time.time()
    compute(a.case, probs)
    print(f"truth {a.case} done in {time.time() - t0:.0f} s -> {truth_path(a.case)}")


if __name__ == "__main__":
    main()
