"""Phase 3: per-problem comparison of two sweep outputs (results/certified_jax/<set>__JAXB_<cfg>.json).

usage: python compare_configs.py <set>[,<set>...] <cfg_ref> <cfg_new> [--tol 1e-9]

Reports, per set, problems whose returned images differ (one-to-one at --tol), whose overflow / unresolved
flag differs, or whose n_unresolved differs, and prints each differing problem.
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import argparse
import json
from pathlib import Path

import numpy as np

OUT = __import__("_paths").RESULTS / "certified_jax"


def load(case, cfg):
    d = json.loads((OUT / f"{case}__JAXB_{cfg}.json").read_text())
    return {r["label"]: r for r in d["problems"]}, d["summary"]


def same_images(a, b, tol):
    a = np.asarray(a, float).reshape(-1, 2)
    b = np.asarray(b, float).reshape(-1, 2)
    if len(a) != len(b):
        return False
    if not len(a):
        return True
    D = np.hypot(*(a[:, None] - b[None]).transpose(2, 0, 1))
    return bool((D.min(1) <= tol).all() and (D.min(0) <= tol).all())


def compare(case, ref, new, tol=1e-9, verbose=True):
    A, _ = load(case, ref)
    Bn, _ = load(case, new)
    diff = {"images": [], "flag": [], "n_unresolved": [], "overflow": [], "lost": []}
    for lab, a in A.items():
        b = Bn[lab]
        if a["refused"]:
            continue
        fa = bool(a["overflow"]) or (a["n_unresolved"] or 0) > 0
        fb = bool(b["overflow"]) or (b["n_unresolved"] or 0) > 0
        if "images" in a and "images" in b and not same_images(a["images"], b["images"], tol):
            diff["images"].append(lab)
        if fa != fb:
            diff["flag"].append(lab)
        if (a["n_unresolved"] or 0) != (b["n_unresolved"] or 0):
            diff["n_unresolved"].append(lab)
        if bool(a["overflow"]) != bool(b["overflow"]):
            diff["overflow"].append(lab)
        if a["lost_in_field"] != b["lost_in_field"]:
            diff["lost"].append(lab)
    if verbose:
        print(f"{case}: {ref} vs {new}: " + ", ".join(f"{k} {len(v)}" for k, v in diff.items()))
        for lab in sorted(set(sum(diff.values(), []))):
            a, b = A[lab], Bn[lab]
            print(
                f"   {lab}: n_unres {a['n_unresolved']} -> {b['n_unresolved']}, overflow {a['overflow']} -> {b['overflow']}, "
                f"lost {a['lost_in_field']} -> {b['lost_in_field']}, images {len(a.get('images', []))} -> {len(b.get('images', []))}, "
                f"faint {b.get('n_faint')}, cut_ovf {b.get('cut_overflow')}"
            )
    return diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sets")
    ap.add_argument("ref")
    ap.add_argument("new")
    ap.add_argument("--tol", type=float, default=1e-9)
    a = ap.parse_args()
    for case in a.sets.split(","):
        compare(case, a.ref, a.new, a.tol)


if __name__ == "__main__":
    main()
