"""Trace the 4,026 (NumPy validation) vs 4,041 (JAX scoring) in-field image counts on the 13 unseen sets.

Reads truth files and the phase-4 JAX per-problem rows only (no solver run).
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CFG = "K128_s0.01_ck_kn32_cc64_sr4_cr256_mf0.1_p4"
UNSEEN = ("field_edge", "galaxy_fresh", "galaxy_subhalo_fresh", "high_mag_pandora", "high_mag_viz", "member_size",
          "member_sweep", "open_fold_cluster", "open_fold_galaxy", "simple_fresh", "smooth_control", "two_plane",
          "viz_cluster_fresh")


def outside(pos, fld):
    return bool(np.abs(np.asarray(pos, float) - np.asarray(fld["origin"], float)).max() > 0.5 * fld["size"])


tot = dict(roots_acc=0, roots_out=0, roots_in=0, lost_out=0, found_out=0, jax_style_in=0)
for case in UNSEEN:
    t = json.loads((ROOT / "results" / "truth" / f"{case}.json").read_text())["problems"]
    j = json.loads((ROOT / "results" / "certified_jax" / f"{case}__JAXB_{CFG}.json").read_text())
    s = j["summary"]
    c = dict(roots_acc=0, roots_out=0, lost_out=0)
    for r in j["problems"]:
        if r["refused"]:
            continue
        rec = t[r["label"]]
        roots = [q for q in rec["roots"] if q["accepted"] and abs(q["magnification"]) > 0.1]
        nout = sum(outside(q["position"], rec["field"]) for q in roots)
        c["roots_acc"] += len(roots)
        c["roots_out"] += nout
        c["lost_out"] += r["lost"] - r["lost_in_field"]
        assert len(roots) == r["roots"], (case, r["label"])
    c["roots_in"] = c["roots_acc"] - c["roots_out"]
    c["found_out"] = c["roots_out"] - c["lost_out"]
    c["jax_style_in"] = c["roots_acc"] - c["lost_out"]
    for k in tot:
        tot[k] += c[k]
    print(f"{case:22s} roots(acc) {c['roots_acc']:5d}  outside field {c['roots_out']:3d}  (lost {c['lost_out']}, found "
          f"{c['found_out']})  in field {c['roots_in']:5d}  'roots - lost outside' {c['jax_style_in']:5d}")
print("TOTAL", tot)
