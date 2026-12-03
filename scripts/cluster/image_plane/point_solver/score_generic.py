"""Solver-agnostic scoring against the oracle truth.

    score_solver(case, problems, solve_fn, name, truth=None, log=print, write=True) -> summary dict

``solve_fn(problem) -> dict`` with keys
    images   (N,2) returned image positions (y, x), after the solver's own magnification cut
    stats    free-form dict; numeric values are summed / averaged over problems in the summary
    flags    optional dict or list (e.g. overflow); kept per problem
    parity_sum  optional int: parity sum of the solver's accepted roots BEFORE its |mu| cut
             (also read from stats["parity_sum"] if present)

Matching (stable interface, shared by several prototypes):
- roots = oracle roots with accepted=True and |mu| > MU_THR (0.1).
- returned images are matched to roots ONE-TO-ONE by the Hungarian algorithm on distance;
  a pair counts only if its distance <= MATCH_TOL (0.01").
- Each returned image without a partner is classified, in this order:
    duplicate          within MATCH_TOL of another returned image that is matched or earlier
    near_oracle_other  within MATCH_TOL of an oracle root that is not a "root" (|mu| <= 0.1 or
                       not accepted): a threshold-edge disagreement, not an error
    spurious           source-plane residual |beta(img) - beta_s| > RES_TOL (1e-8")
    unmatched_real     residual <= RES_TOL: a real root the oracle may have missed (listed)
- Residuals are evaluated with the problem's LensMap; the counters are restored afterwards
  so scoring never adds to the solver's cost.
- For each lost root: position, mu, parity, distance to the nearest mass-profile centre,
  distance to the nearest other accepted oracle root (any |mu|).
- Expected parity sum = sum of parities of all accepted oracle roots (any |mu|).

Writes results/scores/<case>__<name>.json and returns the summary; logs a one-line row.
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import json
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

import cases as cs
import truth as tr

MATCH_TOL = 0.01
RES_TOL = 1e-8
MU_THR = 0.1
SCORE_DIR = cs.RESULTS / "scores"


def _dist(a, b):
    a = np.asarray(a, float).reshape(-1, 2)
    b = np.asarray(b, float).reshape(-1, 2)
    if not len(a) or not len(b):
        return np.full((len(a), len(b)), np.inf)
    return np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])


def match_one_to_one(targets, imgs, tol=MATCH_TOL):
    """Hungarian matching; returns list of (i_target, j_img, d) with d <= tol."""
    d = _dist(targets, imgs)
    if not d.size:
        return []
    big = 1e6
    cost = np.where(d <= tol, d, big)
    ri, ci = linear_sum_assignment(cost)
    return [(int(i), int(j), float(d[i, j])) for i, j in zip(ri, ci) if d[i, j] <= tol]


def _residuals(lm, imgs, beta):
    if not len(imgs):
        return np.zeros(0)
    saved = dict(lm.counts)
    try:
        b = lm.beta(imgs)
    finally:
        lm.counts = saved
    return np.hypot(*(b - np.asarray(beta)[None]).T)


def score_problem(problem, solve_fn, truth_rec, centres=None) -> dict:
    acc = [r for r in truth_rec["roots"] if r["accepted"]]
    roots = [r for r in acc if abs(r["magnification"]) > MU_THR]
    others = [r for r in truth_rec["roots"] if r not in roots]
    targets = np.asarray([r["position"] for r in roots], float).reshape(-1, 2)
    lm = problem.lensmap
    c0 = dict(lm.counts)
    t0 = time.perf_counter()
    out = solve_fn(problem)
    wall = time.perf_counter() - t0
    lm_evals = {k: int(lm.counts[k] - c0[k]) for k in lm.counts}
    imgs = np.asarray(out.get("images", np.zeros((0, 2))), float).reshape(-1, 2)
    pairs = match_one_to_one(targets, imgs)
    found = {i for i, _, _ in pairs}
    matched_imgs = {j for _, j, _ in pairs}

    if centres is None:
        centres = lm.profile_centres()
    all_acc = np.asarray([r["position"] for r in acc], float).reshape(-1, 2)
    lost = []
    for i, r in enumerate(roots):
        if i in found:
            continue
        p = np.asarray(r["position"], float)
        dc = float(np.hypot(*(centres - p).T).min()) if len(centres) else float("nan")
        da = np.hypot(*(all_acc - p).T)
        da = da[da > 1e-9]
        lost.append(
            {
                "position": [float(x) for x in p],
                "mu": float(r["magnification"]),
                "parity": r["parity"],
                "dist_nearest_centre": dc,
                "dist_nearest_other_root": float(da.min()) if len(da) else None,
            }
        )

    unpaired = [j for j in range(len(imgs)) if j not in matched_imgs]
    res = _residuals(lm, imgs[unpaired], problem.beta) if unpaired else np.zeros(0)
    other_pos = np.asarray([r["position"] for r in others], float).reshape(-1, 2)
    dup, near_other, spurious, unmatched_real = [], [], [], []
    for k, j in enumerate(unpaired):
        q = imgs[j]
        prior = [m for m in range(len(imgs)) if m != j and (m in matched_imgs or m < j)]
        rec = {"position": [float(x) for x in q], "residual": float(res[k])}
        if prior and _dist(q, imgs[prior]).min() <= MATCH_TOL:
            dup.append(rec)
        elif len(other_pos) and _dist(q, other_pos).min() <= MATCH_TOL:
            near_other.append(rec)
        elif res[k] > RES_TOL:
            spurious.append(rec)
        else:
            dc = float(np.hypot(*(centres - q).T).min()) if len(centres) else float("nan")
            rec["dist_nearest_centre"] = dc
            rec["dist_nearest_oracle_root"] = (
                float(_dist(q, all_acc).min()) if len(all_acc) else None
            )
            unmatched_real.append(rec)

    stats = dict(out.get("stats", {}))
    psum = out.get("parity_sum", stats.get("parity_sum"))
    return {
        "label": problem.label,
        "roots": len(roots),
        "found": len(found),
        "lost": lost,
        "returned": int(len(imgs)),
        "spurious": len(spurious),
        "spurious_list": spurious,
        "unmatched_real": len(unmatched_real),
        "unmatched_real_list": unmatched_real,
        "duplicates": len(dup),
        "near_oracle_other": len(near_other),
        "max_match_dist": max((d for *_, d in pairs), default=0.0),
        "parity_sum": None if psum is None else int(psum),
        "parity_sum_expected": int(sum(r["parity"] for r in acc)),
        "stats": stats,
        "flags": out.get("flags"),
        "lensmap_evals": lm_evals,
        "wall_s": wall,
        "truth_stable": truth_rec.get("stable"),
    }


def summarise(rows) -> dict:
    n = max(len(rows), 1)
    num = {}
    for r in rows:
        for k, v in r["stats"].items():
            if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
                num.setdefault(k, []).append(float(v))
    psum_rows = [r for r in rows if r["parity_sum"] is not None]
    return {
        "problems": len(rows),
        "roots": sum(r["roots"] for r in rows),
        "found": sum(r["found"] for r in rows),
        "lost": sum(len(r["lost"]) for r in rows),
        "spurious": sum(r["spurious"] for r in rows),
        "unmatched_real": sum(r["unmatched_real"] for r in rows),
        "duplicates": sum(r["duplicates"] for r in rows),
        "near_oracle_other": sum(r["near_oracle_other"] for r in rows),
        "parity_mismatch": sum(r["parity_sum"] != r["parity_sum_expected"] for r in psum_rows),
        "parity_checked": len(psum_rows),
        "stats_total": {k: float(np.sum(v)) for k, v in num.items()},
        "stats_mean": {k: float(np.mean(v)) for k, v in num.items()},
        "stats_max": {k: float(np.max(v)) for k, v in num.items()},
        "lensmap_evals_mean": {
            b: sum(r["lensmap_evals"].get(b, 0) for r in rows) / n
            for b in ("step0", "later", "finish")
        },
        "wall_s": float(sum(r["wall_s"] for r in rows)),
        "unstable_truth": [r["label"] for r in rows if r["truth_stable"] is False],
        "problems_with_loss": [r["label"] for r in rows if r["lost"]],
    }


def table_line(case, name, s, keys=None) -> str:
    keys = keys or list(s["stats_mean"])[:4]
    extra = " ".join(f"{k} {s['stats_mean'][k]:.4g}" for k in keys if k in s["stats_mean"])
    return (
        f"{case:<15} {name:<34} lost {s['lost']:3d}/{s['roots']:<4d} spur {s['spurious']:3d} "
        f"unm_real {s['unmatched_real']:3d} dup {s['duplicates']:3d} parity_bad {s['parity_mismatch']}/"
        f"{s['parity_checked']} | {extra} | wall {s['wall_s']:.1f}s"
    )


def score_solver(
    case, problems, solve_fn, name, truth=None, log=print, write=True, extra=None, table_keys=None
) -> dict:
    truth = truth or tr.load_truth(case)
    missing = [p.truth_key for p in problems if p.truth_key not in truth["problems"]]
    if missing:
        raise SystemExit(f"no truth for {len(missing)} problems of {case} (first: {missing[0]})")
    centres_cache = {}
    rows = []
    for p in problems:
        key = id(p.lensmap.raw_tracer), p.lensmap.source_redshift
        if key not in centres_cache:
            centres_cache[key] = p.lensmap.profile_centres()
        rows.append(score_problem(p, solve_fn, truth["problems"][p.truth_key], centres_cache[key]))
    s = summarise(rows)
    if write:
        SCORE_DIR.mkdir(parents=True, exist_ok=True)
        out = {
            "case": case,
            "config_name": name,
            "match_tol": MATCH_TOL,
            "res_tol": RES_TOL,
            "mu_thr": MU_THR,
            "summary": s,
            "problems": rows,
            **(extra or {}),
        }
        (SCORE_DIR / f"{case}__{name}.json").write_text(json.dumps(out, indent=1, default=float))
    s["table_line"] = table_line(case, name, s, table_keys)
    if log:
        log(s["table_line"])
    return s
