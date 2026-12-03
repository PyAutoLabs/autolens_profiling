"""Environment identity check (2026-12-02, after the reboot): re-run stored phase-7 runs and compare per problem with the
stored rows in results/phase7/val_<set>__<cfg>.json (images bit for bit, flags, per-level counts).

usage: python check_env7.py <set>:<cfg> [<set>:<cfg> ...] [--out NAME]
Runs the same code path as the stored files (run_phase7.run_config, with make_cj and slot rules).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess

import numpy as np

import cases as cs
import run_certified_jax as rcj
import run_phase7 as R7

FLAG_KEYS = ("refused", "overflow", "search_overflow", "newton_overflow", "cut_overflow", "n_unresolved", "n_faint")
COUNT_KEYS = ("n_pass_levels", "n_cut_levels", "n_kept_final", "n_need_newton", "peak_kept", "n_repair_images")


def compare(name, cfg):
    rcj._RATIO.clear()
    probs, scale = R7.set_problems(name)
    _, res, wall, _ = R7.run_config(probs, cfg, scale)
    old = json.loads((R7.OUT / f"val_{name}__{cfg}.json").read_text())["rows"]
    d_img = d_flag = d_cnt = 0
    ex = []
    for p in probs:
        r, o = res[p.label], old[p.label]
        a, b = np.asarray(r["images"], float).reshape(-1, 2), np.asarray(o["images"], float).reshape(-1, 2)
        di = a.shape != b.shape or (len(a) and np.abs(a - b).max() > 0)
        df = any(r.get(k) != o.get(k) for k in FLAG_KEYS)
        dc = any(list(np.asarray(r.get(k)).ravel()) != list(np.asarray(o.get(k)).ravel()) for k in COUNT_KEYS if k in o)
        d_img += int(bool(di)); d_flag += int(df); d_cnt += int(dc)
        if (di or df or dc) and len(ex) < 10:
            ex.append({"label": p.label, "img": bool(di), "flag": bool(df), "count": bool(dc)})
    return {"problems": len(probs), "stored_problems": len(old), "image_differences": d_img, "flag_differences": d_flag,
            "count_differences": d_cnt, "examples": ex, "wall_s": wall}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs", nargs="+")
    ap.add_argument("--out", default="env_identity_2026-12-02")
    a = ap.parse_args()
    import autogalaxy
    out = {"autogalaxy": autogalaxy.__file__, "profiling_root": str(cs._PROF_ROOT),
           "galaxy_commit": os.environ.get("PSR_GALAXY_COMMIT", "?"), "sets": {}}
    for pr in a.pairs:
        name, cfg = pr.split(":", 1)
        out["sets"][f"{name}:{cfg}"] = s = compare(name, cfg)
        print(name, cfg, {k: v for k, v in s.items() if k != "examples"}, flush=True)
    (R7.OUT / f"{a.out}.json").write_text(json.dumps(out, indent=1, default=float))
    R7.progress(f"env identity ({a.out}): " + json.dumps({k: {kk: v[kk] for kk in ("problems", "image_differences", "flag_differences",
                                                                                     "count_differences")} for k, v in out["sets"].items()}))


if __name__ == "__main__":
    main()
