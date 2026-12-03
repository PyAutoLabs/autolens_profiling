"""Oracle truth for the targeted / fresh validation sets (results/truth/<case>.json, same format as truth.py).

usage: python truth_targeted.py <case> [--shard I K]

Problems without ``oracle["local"]`` go through ``truth.compute`` unchanged. Problems with local boxes
(small members) run ``_oracle.solve`` on the full box AND on every local box (finer h, same stability
pass), and the root lists are merged: roots within 1e-6" are one root (the accepted one, else the
smaller residual, is kept). The problem is ``stable`` if every local solve is stable and every root
that made the full-box solve unstable lies inside a local box (where the finer solve supersedes it).
The record gains ``local_boxes`` and ``local_stability``.
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import argparse
import json
import time
from collections import defaultdict

import numpy as np

import cases_targeted as ct
import truth as tr
import _oracle

MERGE_TOL = 1e-6


def _in_box(p, box):
    return box[0] <= p[0] <= box[1] and box[2] <= p[1] <= box[3]


def _merge(res_g, res_locals, local_boxes):
    roots = [dict(r) for r in res_g["roots"]]
    for res in res_locals:
        for r in res["roots"]:
            p = np.asarray(r["position"])
            d = [np.hypot(*(p - np.asarray(q["position"]))) for q in roots]
            j = int(np.argmin(d)) if d else -1
            if j >= 0 and d[j] < MERGE_TOL:
                q = roots[j]
                if (r["accepted"] and not q["accepted"]) or (
                    r["accepted"] == q["accepted"] and r["residual"] < q["residual"]
                ):
                    roots[j] = dict(r)
            else:
                roots.append(dict(r))
    st = res_g["stability"]
    bad = st.get("only_in_coarse", []) + st.get("only_in_fine", [])
    covered = all(any(_in_box(p, b) for b in local_boxes) for p in bad)
    stable = bool(all(r["stability"]["stable"] for r in res_locals) and (st["stable"] or covered))
    stab = dict(st)
    stab["stable"] = stable
    stab["global_stable"] = st["stable"]
    out = {
        "roots": roots,
        "n_accepted": int(sum(r["accepted"] for r in roots)),
        "stability": stab,
        "search": res_g["search"],
        "wall_s": res_g["wall_s"] + sum(r["wall_s"] for r in res_locals),
    }
    return out


def compute(case, problems, log=print):
    plain = [p for p in problems if not p.oracle.get("local")]
    local = [p for p in problems if p.oracle.get("local")]
    if plain:
        tr.compute(case, plain, log=log)
    if not local:
        return tr.load_truth(case)
    data = tr.load_truth(case)
    todo = []
    for p in local:
        old = data["problems"].get(p.truth_key)
        if (
            old
            and list(old["box"]) == list(p.oracle["box"])
            and old["h"] == p.oracle["h"]
            and old.get("local_boxes")
            == [{"box": list(b["box"]), "h": b["h"]} for b in p.oracle["local"]]
        ):
            continue
        todo.append(p)
    log(
        f"truth {case} (local boxes): {len(local)} problems, {len(local) - len(todo)} cached, {len(todo)} to compute"
    )
    groups = defaultdict(list)
    for p in todo:
        groups[id(p.lensmap.raw_tracer)].append(p)
    last = time.time()
    for g in groups.values():
        eq = _oracle.LensEquation(
            g[0].lensmap.raw_tracer, planes=sorted({p.lensmap.plane_index for p in g})
        )
        for p in g:
            t0 = time.perf_counter()
            beta = np.asarray(p.beta, float)
            pi = p.lensmap.plane_index
            res_g = _oracle.solve(eq, pi, beta, tuple(p.oracle["box"]), float(p.oracle["h"]))
            boxes = [tuple(b["box"]) for b in p.oracle["local"]]
            res_l = [
                _oracle.solve(eq, pi, beta, tuple(b["box"]), float(b["h"]))
                for b in p.oracle["local"]
            ]
            merged = _merge(res_g, res_l, boxes)
            rec = tr._record(p, merged, time.perf_counter() - t0)
            rec["local_boxes"] = [{"box": list(b["box"]), "h": b["h"]} for b in p.oracle["local"]]
            rec["local_stability"] = [
                {k: r["stability"][k] for k in ("stable", "n_coarse", "n_fine", "max_shift")}
                for r in res_l
            ]
            rec["global_stable"] = res_g["stability"]["stable"]
            rec["global_n_accepted"] = res_g["n_accepted"]
            data["problems"][p.truth_key] = rec
            log(
                f"  {p.label:<34} roots {rec['n_accepted']:2d} (global {res_g['n_accepted']}) stable {rec['stable']} "
                f"({rec['wall_s']:.1f} s)"
            )
            if time.time() - last > 30:
                tr.save_truth(case, data)
                last = time.time()
        eq.clear_cache()
    tr.save_truth(case, data)
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    t0 = time.time()
    probs = ct.get_targeted(a.case)
    if a.only:
        probs = [p for p in probs if a.only in p.label]
    compute(a.case, probs, log=lambda *x: print(*x, flush=True))
    msg = f"truth {a.case}: {len(probs)} problems in {time.time() - t0:.0f} s"
    print(msg)
    with open(tr.TRUTH_DIR.parent / "_progress_validation.md", "a") as fh:
        fh.write(f"- {time.strftime('%H:%M')} validation: {msg}\n")


if __name__ == "__main__":
    main()
