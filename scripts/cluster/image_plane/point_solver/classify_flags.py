"""Classify every flagged problem (overflow or n_unresolved > 0) of a wild-set JAX run, and say whether the flag was
warranted, using the uncapped NumPy Certified roots (run_wild.py numpy) as reference.

usage: python classify_flags.py <set> [--cfg K256_s0.01_ck_kn32]
       python classify_flags.py grid <set> [--cfg K256_s0.01_ck_kn32]     (an 18-set grid run; oracle truth roots)

Per unresolved final cell (centroid g, final side s, circumradius R = s / sqrt3):
  d      distance from g to the nearest zero-core centre (SIS, SIE, dPIE ra = 0), b its Einstein radius / b0
  mu_g   magnification at g (backend B, autodiff)
  roots  reference roots (NumPy certified, or the oracle for grid sets) within R + s of g, with their mu
Cell class, first match:
  singular_centre   d <= R + s: the cell contains or touches a zero-core centre and the cut test did not clear it
  near_centre_cut   d <= 0.3 b: the cell sits next to a zero-core centre, where the central (or member) image of a
                    source near that profile's cut lies (|mu| ~ d / b); for clusters: a source on a member's cut circle
  near_ring         the model is a near-ring draw (wild_galaxy ring*)
  caustic_pair      |mu_g| >= 10, or >= 2 reference roots within R + s of g (a close pair next to a fold / cusp)
  other
Problem class: the first class, in the order above, among its cells; overflow problems are 'overflow'.
Warranted: the unresolved cells hold a reference root with |mu| > 0.1 (a real image the finish could not certify);
'lost' = such a root that JAX did not return (the flag then prevented a silent loss). Conservative: the cells hold
only |mu| <= 0.1 roots or none.

Writes results/certified_jax/wild/<set>__flags__<cfg>.json (or results/certified_jax/<set>__flags__<cfg>.json).
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import argparse
import json
import math
from collections import Counter

import numpy as np

import solver_certified_jax as SJ
import jax
import jax.numpy as jnp

import run_certified_jax as R

MATCH = 1e-3  # run_wild.MATCH; run_wild is imported lazily (importing cases_wild first changes the open_fold sets' betas)

CLASSES = (
    "overflow",
    "singular_centre",
    "near_centre_cut",
    "near_ring",
    "caustic_pair",
    "other",
    "unclassified_problem_not_reloaded",
)


def zero_core(params):
    c, b = [], []
    if params["sis"]["b"].shape[0]:
        c.append(np.asarray(params["sis"]["c"]))
        b.append(np.asarray(params["sis"]["b"]))
    if params["sie"]["b"].shape[0]:
        c.append(np.asarray(params["sie"]["c"]))
        b.append(np.asarray(params["sie"]["b"]))
    if params["dpie"]["b0"].shape[0]:
        m = np.asarray(params["dpie"]["ra"]) == 0
        c.append(np.asarray(params["dpie"]["c"])[m])
        b.append(np.asarray(params["dpie"]["b0"])[m])
    return (np.concatenate(c), np.concatenate(b)) if c else (np.zeros((0, 2)), np.zeros(0))


def mu_at(params, ratio, X):
    def F(x):
        return x - ratio * SJ.defl_B(params, x[None])[0]

    J = jax.vmap(jax.jacfwd(F))(jnp.asarray(X, float))
    det = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
    return np.asarray(1.0 / det)


def classify(probs, rows, refs, cj_side, ring_of):
    """probs {label: Problem}, rows {label: JAX row}, refs {label: [(pos, mu), ...]} -> per-problem records."""
    out = []
    s = cj_side
    Rc = s / math.sqrt(3)
    cache = {}
    for lab, r in rows.items():
        if r.get("refused") or not (r["overflow"] or r["n_unresolved"] > 0):
            continue
        if (
            lab not in probs
        ):  # grid open_fold sets: problem dropped by run_validation.load_problems (beta mismatch)
            out.append(
                {
                    "label": lab,
                    "class": "unclassified_problem_not_reloaded",
                    "cell_classes": {},
                    "overflow": r["overflow"],
                    "n_unresolved": r["n_unresolved"],
                    "has_ref": False,
                    "warranted": None,
                    "cells": [],
                    "ref_roots_in_unresolved": 0,
                    "ref_bright_in_unresolved": 0,
                    "lost_bright_in_unresolved": 0,
                }
            )
            continue
        p = probs[lab]
        key = id(p.lensmap.raw_tracer)
        if key not in cache:
            cache.clear()
            cj = SJ.CertifiedJax(p.field, 1.0, s_stop=1.0, K=8)
            model, info = cj.model_from_lensmap(p.lensmap)
            cache[key] = model["params"]
        params = cache[key]
        ratio = R.ratio_of(p.lensmap)[0]
        zc, zb = zero_core(params)
        cents = np.asarray(r.get("unresolved_centroids") or [], float).reshape(-1, 2)
        ref = refs.get(lab)
        cells = []
        mus = mu_at(params, ratio, cents) if len(cents) else np.zeros(0)
        for g, mg in zip(cents, mus):
            if len(zc):
                dd = np.hypot(*(zc - g).T)
                j = int(np.argmin(dd))
                d, b = float(dd[j]), float(zb[j])
            else:
                d, b = np.inf, np.nan
            near_roots = (
                []
                if ref is None
                else [(pos, mu) for pos, mu in ref if np.hypot(*(np.asarray(pos) - g)) <= Rc + s]
            )
            if d <= Rc + s:
                c = "singular_centre"
            elif d <= 0.3 * b:
                c = "near_centre_cut"
            elif ring_of(p):
                c = "near_ring"
            elif abs(mg) >= 10 or len(near_roots) >= 2:
                c = "caustic_pair"
            else:
                c = "other"
            cells.append(
                {
                    "centroid": g.tolist(),
                    "class": c,
                    "d_zero_core": d,
                    "b": b,
                    "d_over_b": d / b if b == b else None,
                    "mu_centroid": float(mg),
                    "ref_roots_near": [
                        {"position": list(map(float, pos)), "mu": float(mu)}
                        for pos, mu in near_roots
                    ],
                }
            )
        if r["overflow"]:
            pc = "overflow"
        else:
            cl = {c["class"] for c in cells}
            pc = next(c for c in CLASSES if c in cl)
        held = [
            (pos, mu)
            for c in cells
            for pos, mu in ((q["position"], q["mu"]) for q in c["ref_roots_near"])
        ]
        held = list(
            {tuple(np.round(pos, 9)): (pos, mu) for pos, mu in held}.values()
        )  # a root near 2 cells counts once
        held_bright = [(pos, mu) for pos, mu in held if abs(mu) > 0.1]
        if r.get("lost_positions") is not None:  # grid sets: the scorer's one-to-one losses
            lp = np.asarray(r["lost_positions"], float).reshape(-1, 2)
            lost = [
                (pos, mu)
                for pos, mu in held_bright
                if len(lp) and np.hypot(*(lp - np.asarray(pos)).T).min() < 1e-9
            ]
        else:
            imgs = np.asarray(r.get("images", []), float).reshape(-1, 2)
            lost = [
                (pos, mu)
                for pos, mu in held_bright
                if not len(imgs) or np.hypot(*(imgs - np.asarray(pos)).T).min() > MATCH
            ]
        out.append(
            {
                "label": lab,
                "class": pc,
                "cell_classes": dict(Counter(c["class"] for c in cells)),
                "overflow": r["overflow"],
                "n_unresolved": r["n_unresolved"],
                "has_ref": ref is not None,
                "ref_roots_in_unresolved": len(held),
                "ref_bright_in_unresolved": len(held_bright),
                "lost_bright_in_unresolved": len(lost),
                "min_abs_mu_held": min([abs(m) for _, m in held], default=None),
                "cells": cells,
                "warranted": bool(held_bright) if ref is not None else None,
            }
        )
    return out


def summarize(recs):
    s = {}
    for c in CLASSES:
        rr = [r for r in recs if r["class"] == c]
        if not rr:
            continue
        s[c] = {
            "problems": len(rr),
            "with_reference": sum(r["has_ref"] for r in rr),
            "warranted_bright_root_in_cells": sum(bool(r["warranted"]) for r in rr),
            "lost_bright_root_protected_by_flag": sum(
                r["lost_bright_in_unresolved"] > 0 for r in rr
            ),
            "faint_root_only_in_cells": sum(
                r["has_ref"] and r["ref_roots_in_unresolved"] > 0 and not r["warranted"] for r in rr
            ),
            "no_root_in_cells": sum(r["has_ref"] and r["ref_roots_in_unresolved"] == 0 for r in rr),
        }
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b", nargs="?")
    ap.add_argument("--cfg", default="K256_s0.01_ck_kn32")
    a = ap.parse_args()
    K, s_stop, _ = R.parse_config(a.cfg)
    if a.a == "grid":
        name = a.b
        probs_l, truth = R.load_set(name)
        probs = {p.label: p for p in probs_l}
        d = json.loads((R.OUT / f"{name}__JAXB_{a.cfg}.json").read_text())
        # grid rows have no images: rebuild what classify needs from the per-problem record
        rows = {}
        for r in d["problems"]:
            rows[r["label"]] = {
                "refused": r["refused"],
                "overflow": r["overflow"],
                "n_unresolved": r["n_unresolved"] or 0,
                "unresolved_centroids": r["unresolved_centroids"],
                "lost_positions": [l["position"] for l in r["lost_list"]],
            }
        refs = {}
        for p in probs_l:
            t = truth["problems"][p.truth_key]
            refs[p.label] = [
                (rt["position"], rt["magnification"]) for rt in t["roots"] if rt["accepted"]
            ]
        out_path = R.OUT / f"{name}__flags__{a.cfg}.json"
    else:
        import run_wild as RW

        name = a.a
        probs = {p.label: p for p in RW.problems(name)}
        rows = RW.load_jax(name, a.cfg)
        refs = {}
        import glob

        for f in glob.glob(str(RW.OUT / f"{name}__numpy__*.json")):
            for lab, nr in json.loads(open(f).read()).items():
                if not nr["refused"]:
                    refs[lab] = [(rt["position"], rt["mu"]) for rt in nr["roots"]]
        out_path = RW.OUT / f"{name}__flags__{a.cfg}.json"
    p0 = next(iter(probs.values()))
    scale = R.START[p0.meta["scale"]]
    n_levels = int(math.ceil(math.log2(scale / s_stop))) + 1
    _, _, _, side0 = SJ.lattice(p0.field, scale)
    side = float(side0) / 2 ** (n_levels - 1)
    recs = classify(probs, rows, refs, side, lambda p: "/ring" in p.label)
    summ = summarize(recs)
    out_path.write_text(
        json.dumps(
            {
                "set": name,
                "cfg": a.cfg,
                "final_side": side,
                "flagged": len(recs),
                "summary": summ,
                "problems": recs,
            },
            indent=1,
            default=float,
        )
    )
    print(name, a.cfg, "flagged", len(recs), "final side", round(side, 5))
    for c, v in summ.items():
        print(f"  {c}: {v}")
    R.progress(
        f"flag classification {name} {a.cfg}: {len(recs)} flagged; "
        + "; ".join(
            f"{c} {v['problems']} (bright root in cells {v['warranted_bright_root_in_cells']}, protected loss "
            f"{v['lost_bright_root_protected_by_flag']}, faint only {v['faint_root_only_in_cells']}, none {v['no_root_in_cells']})"
            for c, v in summ.items()
        )
    )


if __name__ == "__main__":
    main()
