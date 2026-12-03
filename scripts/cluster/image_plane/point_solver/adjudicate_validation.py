"""Part 3 adjudication of the validation runs: who is right when a solver and the oracle disagree.

usage: python adjudicate_validation.py <case> [<case> ...]

For each case (reads results/scores/<case>__V_*.json):
1. Every root Adaptive (adapt0, adapt1) loses: run_seed.diagnose (the seed-family diagnosis used for the
   proposed settings) mapped to one cause, plus a dense local search that confirms the oracle root.
2. Every unmatched_real returned by ANY solver (a real-looking root the oracle lacks): dense local search.
3. Every disagreement between Certified and the oracle (an oracle root Certified did not return, in a
   problem it accepted): dense local search on the oracle root, plus Certified's unresolved-cell count.
Dense local search: |beta(theta) - beta_s| on a 201 x 201 lattice of spacing 5e-4" (+-0.05") round the
position, its 8-neighbour local minima (up to 50, smallest first) as Newton starts (damped, FD Jacobian,
60 iterations, step cap 0.01"), roots accepted at |r| < 1e-10" and de-duplicated at 1e-7".
Verdict "real" if a root lies within 1e-5" of the position. Writes results/validation/adjudication__<case>.json.
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import json
import sys
import time

import numpy as np

import run_seed as rs
import run_validation as rv
import score_generic as sg

CAUSES = {
    "outside": "outside the field",
    "dedup": "pair closer than the de-duplication/match tolerance",
    "capped": "capped at K",
    "accept": "Newton did not converge in 10 iterations",
    "iterations": "Newton did not converge in 10 iterations",
    "selection": "selection rule excluded the seed",
    "spacing": "no seed within the basin",
}


def local_search(lm, beta, x0, half=0.05, n=201, max_starts=50):
    saved = dict(lm.counts)
    try:
        beta = np.asarray(beta, float)
        x0 = np.asarray(x0, float)
        ax = np.linspace(-half, half, n)
        yy, xx = np.meshgrid(ax, ax, indexing="ij")
        pts = x0[None] + np.stack([yy.ravel(), xx.ravel()], 1)
        r = lm.beta(pts) - beta[None]
        m = np.hypot(*r.T).reshape(n, n)
        c = m[1:-1, 1:-1]
        ismin = np.ones_like(c, bool)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy or dx:
                    ismin &= c <= m[1 + dy : n - 1 + dy, 1 + dx : n - 1 + dx]
        iy, ix = np.nonzero(ismin)
        order = np.argsort(c[iy, ix])[:max_starts]
        starts = np.stack([ax[iy[order] + 1], ax[ix[order] + 1]], 1) + x0[None]
        starts = np.concatenate([starts, x0[None]])
        x = starts.copy()
        for _ in range(60):
            b = lm.beta(x) - beta[None]
            J = lm.jacobian(x)
            det = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
            with np.errstate(all="ignore"):
                d = -np.stack(
                    [
                        (J[:, 1, 1] * b[:, 0] - J[:, 0, 1] * b[:, 1]) / det,
                        (-J[:, 1, 0] * b[:, 0] + J[:, 0, 0] * b[:, 1]) / det,
                    ],
                    1,
                )
            L = np.hypot(*d.T)
            s = np.where(np.isfinite(L), np.minimum(1.0, 0.01 / np.maximum(L, 1e-300)), 0.0)
            trial = x + s[:, None] * np.nan_to_num(d)
            bt = lm.beta(trial) - beta[None]
            better = np.hypot(*bt.T) < np.hypot(*b.T)
            x[better] = trial[better]
        res = np.hypot(*(lm.beta(x) - beta[None]).T)
        roots = []
        for p, q in zip(x, res):
            if q < 1e-10 and all(np.hypot(*(p - z)) > 1e-7 for z in roots):
                roots.append(p)
        roots = np.asarray(roots).reshape(-1, 2)
        mus = []
        if len(roots):
            J = lm.jacobian(roots)
            mus = (1.0 / (J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0])).tolist()
        d0 = np.hypot(*(roots - x0).T) if len(roots) else np.zeros(0)
        k = int(np.argmin(d0)) if len(d0) else -1
        return {
            "local_roots": roots.tolist(),
            "local_mu": mus,
            "lattice_min_residual": float(m.min()),
            "dist_nearest_local_root": float(d0[k]) if k >= 0 else None,
            "mu_nearest": float(mus[k]) if k >= 0 else None,
            "verdict": "real" if (k >= 0 and d0[k] < 1e-5) else "not real",
        }
    finally:
        lm.counts = saved


def cause_of(diag, lost):
    if lost.get("outside_field"):
        return CAUSES["outside"]
    dor = lost.get("dist_nearest_other_root")
    if dor is not None and dor < 1e-6:
        return CAUSES["dedup"]
    w = diag.get("why", "")
    if w.startswith("capped"):
        c = CAUSES["capped"]
    elif w.startswith("reached by candidate"):
        c = CAUSES["accept"] + " (reached, residual above the acceptance test)"
    elif w.startswith("iterations"):
        c = CAUSES["iterations"]
    elif w.startswith("selection"):
        c = CAUSES["selection"]
    elif w.startswith("seed spacing"):
        c = CAUSES["spacing"]
    elif w == "outside field":
        c = CAUSES["outside"]
    else:
        c = "other: " + w
    if dor is not None and dor < sg.MATCH_TOL:
        c += f' [other root {dor:.4f}" away, < match tolerance]'
    return c


def adjudicate(case, log=print):
    probs, truth = rv.load_problems(case)
    pmap = {p.label: p for p in probs}
    out = {
        "case": case,
        "adaptive_losses": [],
        "unmatched_real": [],
        "certified_disagreements": [],
        "lost_root_checks": [],
    }
    checked = {}

    def check(label, pos):
        key = (label, round(pos[0], 7), round(pos[1], 7))
        if key not in checked:
            p = pmap[label]
            checked[key] = local_search(p.lensmap, p.beta, pos)
        return checked[key]

    for solver in rv.SOLVERS:
        f = sg.SCORE_DIR / f"{case}__V_{solver}.json"
        if not f.exists():
            continue
        sc = json.loads(f.read_text())
        for row in sc["problems"]:
            lab = row["label"]
            p = pmap.get(lab)
            if p is None:
                continue
            for u in row["unmatched_real_list"]:
                a = check(lab, u["position"])
                trec = truth["problems"][p.truth_key]
                in_box = (
                    rv.outside_field(
                        u["position"],
                        {
                            "origin": (
                                0.5 * (trec["box"][0] + trec["box"][1]),
                                0.5 * (trec["box"][2] + trec["box"][3]),
                            ),
                            "size": trec["box"][1] - trec["box"][0],
                        },
                    )
                    is False
                )
                out["unmatched_real"].append(
                    {
                        "solver": solver,
                        "label": lab,
                        **u,
                        "in_oracle_box": in_box,
                        "oracle_stable": trec["stable"],
                        **a,
                        "verdict_full": (
                            "oracle missed a real root"
                            if a["verdict"] == "real" and in_box
                            else "real root outside the oracle box"
                            if a["verdict"] == "real"
                            else "solver root not confirmed"
                        ),
                    }
                )
            if solver in ("adapt0", "adapt1"):
                cfg = rv.frozen_cfg(solver, p.meta["scale"])
                for l in row["lost"]:
                    try:
                        d = rs.diagnose(p, cfg, l)
                    except Exception as e:  # noqa: BLE001
                        d = {"why": f"diagnose failed: {e}"}
                    a = check(lab, l["position"])
                    out["adaptive_losses"].append(
                        {
                            "solver": solver,
                            "label": lab,
                            **l,
                            "diagnosis": d,
                            "cause": cause_of(d, l),
                            "oracle_root_check": a["verdict"],
                            "check": a,
                            "truth_stable": row.get("truth_stable"),
                            "meta": {k: v for k, v in p.meta.items() if k != "vector"},
                        }
                    )
            elif solver == "cert":
                cert = row.get("cert") or {}
                if cert.get("refused"):
                    continue
                for l in row["lost"]:
                    a = check(lab, l["position"])
                    out["certified_disagreements"].append(
                        {
                            "label": lab,
                            **l,
                            "oracle_root_check": a["verdict"],
                            "check": a,
                            "cert_unresolved_cells": cert.get("unresolved"),
                            "cert_aborted": (cert.get("flags") or {}).get("aborted"),
                        }
                    )
            else:
                for l in row["lost"]:
                    if row.get("truth_stable") is False:
                        a = check(lab, l["position"])
                        out["lost_root_checks"].append(
                            {"solver": solver, "label": lab, **l, "oracle_root_check": a["verdict"]}
                        )
    path = rv.OUT / f"adjudication__{case}.json"
    path.write_text(json.dumps(out, indent=1, default=float))
    msg = (
        f"adjudication {case}: adaptive losses {len(out['adaptive_losses'])}, unmatched_real "
        f"{len(out['unmatched_real'])} ({sum(u['verdict'] == 'real' for u in out['unmatched_real'])} real), "
        f"certified disagreements {len(out['certified_disagreements'])}"
    )
    log(msg)
    with open(rv.ct.cs.RESULTS / "_progress_validation.md", "a") as fh:
        fh.write(f"- {time.strftime('%H:%M')} validation: {msg}\n")
    return out


if __name__ == "__main__":
    for c in sys.argv[1:]:
        adjudicate(c)
