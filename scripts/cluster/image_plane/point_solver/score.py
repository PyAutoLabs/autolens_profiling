"""Score a solver config on a list of problems against the oracle truth.

usage: python score.py <case> [--n N] [--keep strict|fraction] [--f F] [--scale S] [--finishing D0|D1]
                              [--retain R] [--nd ND] [--n-tol-steps K]

A root is an oracle root with accepted=True and |mu| > 0.1 (the solver's magnification
threshold). It is found when a returned image matches it one-to-one within 0.01".
For each lost root: ``lost_step`` = the step whose keep decision dropped it, i.e. the last step
whose search set still contains it (``first_absent_step`` = lost_step + 1 is the first step at
which no search-set triangle contains it); ``lost_stage`` "search". If it is in every search set
but not kept at the last step: lost_step = last step, stage "final_keep"; if kept at the last
step but dropped by finishing: stage "finish"; if not even in the step-0 lattice: lost_step -1,
stage "outside_lattice".
``spurious``: returned images with no accepted oracle root (any |mu|) within 0.01".
``duplicates``: returned images within 0.01" of an earlier returned image (the brief's definition;
it also counts a genuine close pair of roots); ``duplicates_unmatched``: returned images not
matched to a root and within 0.01" of another returned image (rows written after 17:20 only).
Writes results/scores/<case>__<config-name>.json.
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import argparse
import json
import time

import numpy as np

import cases as cs
import solver_proto as sp
import truth as tr
import _oracle

MATCH_TOL = 0.01
SCORE_DIR = cs.RESULTS / "scores"


def config_name(cfg: sp.SolverConfig) -> str:
    keep = cfg.keep if isinstance(cfg.keep, str) else getattr(cfg.keep, "__name__", "custom")
    k = {"strict": "A0", "fraction": f"A1f{cfg.f:g}"}.get(keep, keep)
    if keep != "strict" and cfg.n_tol_steps is not None:
        k += f"t{cfg.n_tol_steps}"
    return f"{k}_s{cfg.scale:g}_nd{cfg.neighbor_degree}_r{cfg.retain}_{cfg.finishing}"


def score_problem(problem, cfg, truth_rec, centres=None) -> dict:
    thr = cfg.magnification_threshold
    acc = [r for r in truth_rec["roots"] if r["accepted"]]
    roots = [r for r in acc if abs(r["magnification"]) > thr]
    targets = np.asarray([r["position"] for r in roots], float).reshape(-1, 2)
    out = sp.solve(problem.lensmap, problem.beta, problem.field, cfg, targets=targets)
    imgs = out["images"]
    pairs, _, _ = _oracle._match(targets, imgs)
    found = {i for i, j, d in pairs if d < MATCH_TOL}
    if centres is None:
        centres = problem.lensmap.profile_centres()
    recs = out["records"]
    n_steps = out["n_steps"]
    lost = []
    for i, r in enumerate(roots):
        if i in found:
            continue
        # a record without target flags is an empty search set (the loop stopped): lost there
        ins = [rec["target_in_search"][i] if "target_in_search" in rec else False for rec in recs]
        absent = next((s for s, v in enumerate(ins) if not v), None)
        if absent == 0:
            step, stage = -1, "outside_lattice"
        elif absent is not None:
            step, stage = absent - 1, "search"
        elif recs and recs[-1].get("target_in_kept", [False] * len(roots))[i]:
            step, stage = len(recs) - 1, "finish"
        else:
            step, stage = len(recs) - 1, "final_keep"
        p = np.asarray(r["position"])
        dc = float(np.hypot(*(centres - p).T).min()) if len(centres) else float("nan")
        lost.append(
            {
                "position": r["position"],
                "lost_step": int(step),
                "lost_stage": stage,
                "first_absent_step": absent,
                "abs_mu": abs(r["magnification"]),
                "parity": r["parity"],
                "dist_nearest_centre": dc,
            }
        )
    all_acc = np.asarray([r["position"] for r in acc], float).reshape(-1, 2)
    spurious = 0
    for q in imgs:
        if not len(all_acc) or np.hypot(*(all_acc - q).T).min() > MATCH_TOL:
            spurious += 1
    dups = sum(
        1
        for a in range(len(imgs))
        if any(np.hypot(*(imgs[a] - imgs[b])) < MATCH_TOL for b in range(a))
    )
    matched_imgs = {j for i, j, d in pairs if d < MATCH_TOL}
    dups_unmatched = sum(
        1
        for a in range(len(imgs))
        if a not in matched_imgs
        and any(np.hypot(*(imgs[a] - imgs[b])) < MATCH_TOL for b in range(len(imgs)) if b != a)
    )
    return {
        "label": problem.label,
        "roots": len(roots),
        "found": len(found),
        "lost": lost,
        "returned": int(len(imgs)),
        "spurious": spurious,
        "duplicates": dups,
        "duplicates_unmatched": dups_unmatched,
        "images": np.round(imgs, 6).tolist(),
        "evals": out["counts"],
        "max_kept": out["max_kept"],
        "wall_s": out["wall_s"],
        "searched_per_step": [r["searched"] for r in recs],
        "kept_per_step": [r["kept"] for r in recs],
        "kept_strict_per_step": [r["kept_strict"] for r in recs],
        "evals_per_step": [r["evals"] for r in recs],
        "finish": out["finish"],
        "truth_stable": truth_rec["stable"],
        "n_steps": n_steps,
    }


def summarise(rows) -> dict:
    lost = [l for r in rows for l in r["lost"]]
    hist = {}
    for l in lost:
        key = str(l["lost_step"]) if l["lost_stage"] == "search" else l["lost_stage"]
        hist[key] = hist.get(key, 0) + 1
    ev = {b: int(sum(r["evals"][b] for r in rows)) for b in ("step0", "later", "finish")}
    n = max(len(rows), 1)
    return {
        "problems": len(rows),
        "roots": sum(r["roots"] for r in rows),
        "found": sum(r["found"] for r in rows),
        "lost": len(lost),
        "lost_by_step": hist,
        "spurious": sum(r["spurious"] for r in rows),
        "duplicates": sum(r["duplicates"] for r in rows),
        "evals_total": ev,
        "evals_mean_per_problem": {b: v / n for b, v in ev.items()},
        "max_kept": max((r["max_kept"] for r in rows), default=0),
        "wall_s": float(sum(r["wall_s"] for r in rows)),
        "unstable_truth": [r["label"] for r in rows if r["truth_stable"] is False],
        "problems_with_loss": [r["label"] for r in rows if r["lost"]],
    }


def write_scores(case, cfg, rows, extra=None) -> dict:
    SCORE_DIR.mkdir(parents=True, exist_ok=True)
    s = summarise(rows)
    name = cfg.name
    out = {
        "case": case,
        "config_name": name,
        "config": cfg.to_dict(),
        "match_tol": MATCH_TOL,
        "summary": s,
        "problems": rows,
        **(extra or {}),
    }
    (SCORE_DIR / f"{case}__{name}.json").write_text(json.dumps(out, indent=1))
    return s


def table_line(case, name, s) -> str:
    e = s["evals_mean_per_problem"]
    return (
        f"{case:<15} {name:<26} lost {s['lost']:3d}/{s['roots']:<4d} spur {s['spurious']:3d} dup {s['duplicates']:4d} "
        f"evals/prob step0 {e['step0']:9.0f} later {e['later']:8.0f} finish {e['finish']:6.0f} "
        f"maxkept {s['max_kept']:5d} wall {s['wall_s']:6.1f}s lost@ {s['lost_by_step']}"
    )


def score(case, problems, cfg, truth=None, log=print) -> dict:
    truth = truth or tr.load_truth(case)
    missing = [p.truth_key for p in problems if p.truth_key not in truth["problems"]]
    if missing:
        raise SystemExit(
            f"no truth for {len(missing)} problems of {case} (first: {missing[0]}); run truth.py {case}"
        )
    rows = [score_problem(p, cfg, truth["problems"][p.truth_key]) for p in problems]
    s = write_scores(case, cfg, rows)
    log(table_line(case, cfg.name, s))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--keep", default="strict")
    ap.add_argument("--f", type=float, default=0.1)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--finishing", default="D0")
    ap.add_argument("--retain", type=int, default=0)
    ap.add_argument("--nd", type=int, default=1)
    ap.add_argument("--n-tol-steps", type=int, default=None)
    a = ap.parse_args()
    cfg = sp.SolverConfig(
        keep=a.keep,
        f=a.f,
        scale=a.scale,
        finishing=a.finishing,
        retain=a.retain,
        neighbor_degree=a.nd,
        n_tol_steps=a.n_tol_steps,
    )
    cfg.name = config_name(cfg)
    n = cs.DEFAULT_COUNTS[a.case] if a.n is None else a.n
    t0 = time.time()
    score(a.case, cs.get_problems(a.case, n=n), cfg)
    print(f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
