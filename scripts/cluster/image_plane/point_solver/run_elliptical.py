"""Runners for the elliptical-dPIE work (2026-11-30). Results in results/elliptical/, milestones in
results/_progress_elliptical.md (never in the phase-1..4 progress files).

usage:
  python run_elliptical.py identity                 phase-4 config on the 5 tuning sets vs the stored phase-4 results
  python run_elliptical.py jax <set> [--config C]   phase-4 JAX config on an elliptical set, scored against its truth
  python run_elliptical.py numpy <set> [--n N]      uncapped NumPy certified solver on a set (sample), vs truth / JAX
  python run_elliptical.py fallback <set>           two more levels (K 256, s_stop 0.0025", Newton 64) on flagged problems
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import argparse
import json
import subprocess
import time

import numpy as np

import solver_certified_jax as SJ
import run_certified_jax as rcj
import cases as cs

OUT = cs.RESULTS / "elliptical"
PROG = cs.RESULTS / "_progress_elliptical.md"
P4 = "K128_s0.01_ck_kn32_cc64_sr4_cr256_mf0.1_p4"  # phase 4 as published
P4_OLD = P4 + "_ol"  # phase-5 code with the old lattice / finish option
P5 = "K128_s0.01_ck_kn32_cc64_sr4_cr256_mf0.1_p5"  # phase 5: the fixed solver (default options)
FALLBACK = "K256_s0.0025_ck_kn64_cc64_sr4_cr256_mf0.1_p5"


def head():
    return subprocess.run(
        ["git", "-C", __import__("_paths").GALAXY_REPO, "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
    ).stdout.strip()


def progress(msg):
    with open(PROG, "a") as fh:
        fh.write(f"- {time.strftime('%Y-%m-%d %H:%M')} [PyAutoGalaxy {head()}] {msg}\n")


def load_avg():
    return float(open("/proc/loadavg").read().split()[0])


def run_config(probs, cfg, scale):
    K, s_stop, opts = rcj.parse_config(cfg)
    cj = SJ.CertifiedJax(
        probs[0].field, scale, s_stop=s_stop, K=K, backend="B", tables=SJ.build_tables(), **opts
    )
    t0 = time.perf_counter()
    res, tc = rcj.run_solver(cj, probs)
    return cj, res, time.perf_counter() - t0, tc


def identity():
    """The phase-4 configuration, re-run with the elliptical hooks in place, must equal the stored phase-4 runs."""
    out = {}
    for case in rcj.TUNING:
        probs, truth = rcj.load_set(case)
        scale = rcj.START[probs[0].meta["scale"]]
        cj, res, wall, _ = run_config(probs, P4_OLD, scale)
        s, rows = rcj.score(case, probs, truth, res, "JAXB_" + P4_OLD)
        old = json.loads((cs.RESULTS / "certified_jax" / f"{case}__JAXB_{P4}.json").read_text())
        oldrows = {r["label"]: r for r in old["problems"]}
        n_img_diff = n_flag_diff = n_count_diff = 0
        max_shift = 0.0
        for r in rows:
            o = oldrows[r["label"]]
            a, b = (
                np.asarray(r["images"], float).reshape(-1, 2),
                np.asarray(o["images"], float).reshape(-1, 2),
            )
            if a.shape != b.shape:
                n_img_diff += 1
            elif len(a):
                d = np.hypot(*(a[:, None] - b[None]).transpose(2, 0, 1)).min(1)
                max_shift = max(max_shift, float(d.max()))
                n_img_diff += int(d.max() > 0)
            for k in ("overflow", "n_unresolved", "n_faint", "refused", "cut_overflow"):
                if r.get(k) != o.get(k):
                    n_flag_diff += 1
                    break
            for k in ("n_pass_levels", "n_cut_levels", "n_kept_final", "n_need_newton"):
                if r.get(k) != o.get(k):
                    n_count_diff += 1
                    break
        out[case] = {
            "problems": len(rows),
            "image_set_differences": n_img_diff,
            "max_image_shift": max_shift,
            "flag_differences": n_flag_diff,
            "count_differences": n_count_diff,
            "wall_s": wall,
            "lost_in_field": s["lost_in_field"],
            "silent": s["silent_losses"],
            "unresolved": s["unresolved_problems"],
        }
        print(case, out[case], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "identity_phase4_oldlattice.json").write_text(json.dumps(out, indent=1))
    tot = {
        k: sum(v[k] for v in out.values())
        for k in ("problems", "image_set_differences", "flag_differences", "count_differences")
    }
    progress(
        f"identity: {P4_OLD} (phase-5 code, old-lattice option) with the elliptical hooks on the 5 tuning sets vs the stored phase-4 runs: {tot}, "
        f"max image shift {max(v['max_image_shift'] for v in out.values()):.1e}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("set", nargs="?")
    ap.add_argument("--config", default=P5)
    ap.add_argument("--n", type=int, default=None)
    a = ap.parse_args()
    if a.cmd == "identity":
        identity()
    else:
        import run_elliptical_sets as res_

        res_.dispatch(a)


if __name__ == "__main__":
    main()
