"""Run and score the Certified solver against the cached oracle truth.

usage:
  python run_certified.py <case> --scales 1.0 [--n N] [--only SUBSTR] [--mode full] [--offset DY DX]
                                 [--no-classify] [--tag TAG] [--shard I K]
  (tables for results/certified_summary.md: python report_certified.py)

Each run writes
  results/scores/<case>__<name>.json        (score_generic: one-to-one matching, unmatched_real list)
  results/certified/<case>__<name>.json     (per problem: levels, kept/evals per level, roots,
                                             unresolved cells, oracle-root fate per level, adjudication
                                             of certified roots the oracle does not have)
Oracle-root fate (roots = accepted, |mu| > 0.1):
  found              matched one-to-one (<= 0.01") to a certified image
  outside_lattice    not inside the step-0 lattice (the guarantee is relative to the lattice)
  excluded@k         inside the search set at level k but not kept: A GUARANTEE FAILURE
  final_uncertified  inside a final kept cell but not certified (unresolved / |mu| disagreement)
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import argparse
import json
import math
import time

import numpy as np

import cases as cs
import truth as tr
import solver_certified as SC
import score_generic as sg

OUT = cs.RESULTS / "certified"
DEFAULT_SCALES = {
    "galaxy": (0.4, 0.2),
    "galaxy_subhalo": (0.4, 0.2),
    "simple": (2.0, 1.0, 0.5),
    "viz_cluster": (2.0, 1.0, 0.5),
    "pandora": (2.0, 1.0, 0.5),
}
BASELINE_SCALES = {
    "galaxy": (0.2, 0.05),
    "galaxy_subhalo": (0.2, 0.05),
    "simple": (1.0, 0.1),
    "viz_cluster": (1.0, 0.1),
    "pandora": (1.0, 0.1),
}


def oracle_roots(rec, thr=0.1):
    acc = [r for r in rec["roots"] if r["accepted"]]
    return [r for r in acc if abs(r["magnification"]) > thr], acc


def adjudicate(lm, beta, root, oracle_all, box):
    """Dense local search round a certified root the oracle lacks: lean Newton from a 31 x 31 grid of
    starts in +-0.03" (spacing 0.002"), distinct roots at 1e-7", FD |mu| at two steps."""
    saved = dict(lm.counts)
    try:
        x0 = np.asarray(root["position"], float)
        g = np.arange(-15, 16) * 0.002
        starts = (x0[None, None] + np.stack(np.meshgrid(g, g, indexing="ij"), -1)).reshape(-1, 2)
        x, r = SC.newton_lean(lm, starts, np.asarray(beta, float), max_step=0.01)
        ok = np.isfinite(r) & (r < 1e-10)
        found = []
        for p in x[ok]:
            if all(np.hypot(*(p - q)) > 1e-7 for q in found):
                found.append(p)
        found = np.asarray(found).reshape(-1, 2)
        d_root = float(np.hypot(*(found - x0).T).min()) if len(found) else None
        mus = []
        for h in (1e-5, 1e-6):
            J = lm.jacobian(x0[None], step=h)[0]
            mus.append(float(1.0 / (J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0])))
        res = float(np.hypot(*(lm.beta(x0[None])[0] - beta)))
        oa = np.asarray([o["position"] for o in oracle_all], float).reshape(-1, 2)
        d_or = float(np.hypot(*(oa - x0).T).min()) if len(oa) else None
        y0, y1, x0b, x1b = box
        in_box = bool(y0 <= x0[0] <= y1 and x0b <= x0[1] <= x1b)
        verdict = (
            "real root (oracle miss)"
            if (d_root is not None and d_root < 1e-6 and res < 1e-10 and in_box)
            else "real root outside the oracle box"
            if (d_root is not None and d_root < 1e-6 and not in_box)
            else "NOT confirmed"
        )
        return {
            "local_roots_found": len(found),
            "dist_local_root": d_root,
            "residual": res,
            "mu_fd": mus,
            "dist_nearest_oracle_root_any": d_or,
            "in_oracle_box": in_box,
            "verdict": verdict,
            "local_roots": found.tolist(),
        }
    finally:
        lm.counts = saved


def run(
    case,
    scales,
    n=None,
    only=None,
    mode="full",
    offset=(0.0, 0.0),
    classify=True,
    tag="",
    log=print,
    shard=None,
):
    n = cs.DEFAULT_COUNTS[case] if n is None else n
    probs = cs.get_problems(case, n=n)
    if only:
        probs = [p for p in probs if only in p.label]
    truth = tr.load_truth(case)
    probs = [p for p in probs if p.truth_key in truth["problems"]]
    if shard:
        i, k = shard
        probs = probs[i::k]
        tag = (tag + "_" if tag else "") + f"sh{i}of{k}"
    OUT.mkdir(parents=True, exist_ok=True)
    lb_cache = {}
    summaries = {}
    for scale in scales:
        cfg = SC.CertConfig(scale=scale, mode=mode, offset=tuple(offset), classify=classify)
        name = cfg.label() + (f"_{tag}" if tag else "") + ("" if classify else "_noclf")
        details = []

        def solve_fn(p):
            rec = truth["problems"][p.truth_key]
            roots, acc = oracle_roots(rec)
            tg = np.asarray([r["position"] for r in roots], float).reshape(-1, 2)
            key = (id(p.lensmap.raw_tracer), p.lensmap.source_redshift)
            if key not in lb_cache:
                lb_cache.clear()
                lb_cache[key] = SC.B.lens_bounds(p.lensmap)
            o = SC.solve_certified(p.lensmap, p.beta, p.field, cfg, targets=tg, lb=lb_cache[key])
            fate = []
            for i in range(len(tg)):
                ins = [lv.get("target_in_search", [False] * len(tg))[i] for lv in o["levels"]]
                kept = [lv.get("target_in_kept", [False] * len(tg))[i] for lv in o["levels"]]
                if not ins or not ins[0]:
                    f = "outside_lattice"
                else:
                    k = next((j for j, (a, b) in enumerate(zip(ins, kept)) if a and not b), None)
                    f = f"excluded@{k}" if k is not None else "in_final"
                fate.append(f)
            det = {
                "label": p.label,
                "refused": bool(o.get("refused")),
                "flags": o["flags"],
                "kept_per_level": o.get("kept_per_level", []),
                "searched_per_level": o.get("searched_per_level", []),
                "evals_per_level": o.get("evals_per_level", []),
                "counts": o["counts"],
                "peak_kept": o.get("peak_kept"),
                "n_final_cells": o.get("n_final_cells"),
                "cell_status": o.get("cell_status"),
                "classifier": o.get("classifier"),
                "roots": o.get("roots", []),
                "unresolved": o.get("unresolved", []),
                "target_fate": fate,
                "oracle_roots": [r["position"] for r in roots],
                "oracle_mu": [r["magnification"] for r in roots],
                "wall_s": o["wall_s"],
                "ratio": o.get("ratio"),
                "families": o.get("families"),
            }
            details.append(det)
            stats = {
                "peak_kept": o.get("peak_kept", 0) or 0,
                "n_final_cells": o.get("n_final_cells", 0) or 0,
                "evals_step0": o["counts"]["step0"],
                "evals_later": o["counts"]["later"],
                "evals_finish": o["counts"]["finish"],
                "evals_total": sum(o["counts"].values()),
                "n_certified_roots": len(o.get("roots", [])),
                "n_unresolved": len(o.get("unresolved", [])),
                "n_excluded_oracle_roots": sum(f.startswith("excluded") for f in fate),
            }
            psum = o.get("parity_sum_all_certified")
            return {"images": o["images"], "stats": stats, "flags": o["flags"], "parity_sum": psum}

        t0 = time.time()
        s = sg.score_solver(
            case,
            probs,
            solve_fn,
            name,
            truth=truth,
            log=None,
            table_keys=["peak_kept", "evals_total", "n_unresolved", "n_excluded_oracle_roots"],
        )
        # adjudicate certified roots the oracle lacks (|mu| > 0.1 images unmatched but real)
        rows = json.loads((sg.SCORE_DIR / f"{case}__{name}.json").read_text())["problems"]
        adj = []
        pmap = {p.label: p for p in probs}
        for row, det in zip(rows, details):
            det["score"] = {
                k: row[k]
                for k in (
                    "found",
                    "roots",
                    "lost",
                    "spurious",
                    "unmatched_real",
                    "duplicates",
                    "near_oracle_other",
                    "parity_sum",
                    "parity_sum_expected",
                )
            }
            for um in row["unmatched_real_list"]:
                p = pmap[row["label"]]
                rr = min(
                    det["roots"],
                    key=lambda q: np.hypot(*(np.asarray(q["position"]) - um["position"])),
                )
                a = adjudicate(
                    p.lensmap,
                    p.beta,
                    rr,
                    [r for r in truth["problems"][p.truth_key]["roots"]],
                    truth["problems"][p.truth_key]["box"],
                )
                a.update(
                    label=row["label"],
                    position=rr["position"],
                    mu=rr["mu"],
                    residual=rr["residual"],
                    rho=rr["rho"],
                    kappa=rr["kappa"],
                    dist_nearest_centre=um.get("dist_nearest_centre"),
                )
                adj.append(a)
            # lost oracle roots: attach fate
            for lr in row["lost"]:
                tg = np.asarray(det["oracle_roots"], float).reshape(-1, 2)
                i = int(np.argmin(np.hypot(*(tg - lr["position"]).T)))
                lr["fate"] = det["target_fate"][i] if det["target_fate"] else None
            det["lost"] = row["lost"]
        fates = {}
        for det in details:
            for lr in det.get("lost", []):
                fates[lr.get("fate")] = fates.get(lr.get("fate"), 0) + 1
        summ = {
            "case": case,
            "name": name,
            "config": cfg.__dict__,
            "problems": len(probs),
            "score_summary": s,
            "lost_by_fate": fates,
            "adjudication": adj,
            "wall_s": time.time() - t0,
            "peak_kept_max": max((d["peak_kept"] or 0 for d in details), default=0),
            "peak_kept_median": float(np.median([d["peak_kept"] or 0 for d in details]))
            if details
            else 0,
            "refused": sum(d["refused"] for d in details),
            "overflow_at_cap": {
                c: sum(bool((d["flags"].get("overflow_at_cap") or {}).get(c)) for d in details)
                for c in ("20", "100", "500")
            },
        }
        (OUT / f"{case}__{name}.json").write_text(
            json.dumps({"summary": summ, "problems": details}, indent=1, default=float)
        )
        summaries[scale] = summ
        log(
            f"{case:<15} {name:<26} found {s['found']}/{s['roots']} lost {s['lost']} {fates} unm_real {s['unmatched_real']} "
            f"spur {s['spurious']} | peak kept max {summ['peak_kept_max']} med {summ['peak_kept_median']:.0f} | "
            f"evals/prob {s['stats_mean'].get('evals_total', 0):.0f} (s0 {s['stats_mean'].get('evals_step0', 0):.0f} "
            f"later {s['stats_mean'].get('evals_later', 0):.0f} fin {s['stats_mean'].get('evals_finish', 0):.0f}) "
            f"unres {s['stats_total'].get('n_unresolved', 0):.0f} | {summ['wall_s']:.0f}s"
        )
        with open(cs.RESULTS / "_progress_certified.md", "a") as fh:
            fh.write(
                f"- {time.strftime('%H:%M')} certified run {case} {name}: found {s['found']}/{s['roots']} lost {s['lost']} "
                f"{fates}, unmatched_real {s['unmatched_real']}, peak kept {summ['peak_kept_max']}, "
                f"evals/prob {s['stats_mean'].get('evals_total', 0):.0f}, unresolved {s['stats_total'].get('n_unresolved', 0):.0f}\n"
            )
    return summaries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case", nargs="?")
    ap.add_argument("--scales", type=float, nargs="*")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--only", default=None)
    ap.add_argument("--mode", default="full")
    ap.add_argument("--offset", type=float, nargs=2, default=(0.0, 0.0))
    ap.add_argument("--no-classify", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument(
        "--shard", type=int, nargs=2, default=None, help="i k: every k-th problem from i"
    )
    a = ap.parse_args()
    scales = a.scales or DEFAULT_SCALES[a.case]
    run(
        a.case,
        scales,
        n=a.n,
        only=a.only,
        mode=a.mode,
        offset=a.offset,
        classify=not a.no_classify,
        tag=a.tag,
        shard=a.shard,
    )


if __name__ == "__main__":
    main()
