"""Phase 3: are the truth files (oracle run with PyAutoGalaxy 5a2968f7) still a valid reference under the current
library? Every accepted truth root with |mu| > 0.1 of the five tuning sets is re-converged with Newton on the
CURRENT library's lens map (LensMap.beta, finite-difference Jacobian), from the truth position, for the truth beta.
Reports the largest |x_new - x_truth| and residuals.

usage: python check_truth_library.py [--sets galaxy,galaxy_subhalo,simple,viz_cluster,pandora]
"""
from __future__ import annotations

import argparse
import json
import subprocess

import numpy as np

import run_certified_jax as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="galaxy,galaxy_subhalo,simple,viz_cluster,pandora")
    a = ap.parse_args()
    commit = subprocess.run(["git", "-C", "/home/jammy/Code/PyAutoLabs/galaxy/PyAutoGalaxy", "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    out = {"pyautogalaxy": commit, "sets": {}}
    for case in a.sets.split(","):
        probs, truth = R.load_set(case)
        shifts, res0, res1 = [], [], []
        worst = None
        for p in probs:
            for q in truth["problems"][p.truth_key]["roots"]:
                if not q["accepted"] or abs(q["magnification"]) <= 0.1:
                    continue
                x0 = np.asarray(q["position"], float)
                x = x0.copy()
                r0 = float(np.hypot(*(p.lensmap.beta(x[None])[0] - p.beta)))
                for _ in range(6):
                    F = p.lensmap.beta(x[None])[0] - p.beta
                    J = p.lensmap.jacobian(x[None])[0]
                    x = x - np.linalg.solve(J, F)
                r1 = float(np.hypot(*(p.lensmap.beta(x[None])[0] - p.beta)))
                d = float(np.hypot(*(x - x0)))
                shifts.append(d); res0.append(r0); res1.append(r1)
                if worst is None or d > worst["shift"]:
                    worst = {"label": p.label, "position": x0.tolist(), "mu": q["magnification"], "shift": d,
                             "residual_at_truth": r0, "residual_after": r1}
        row = {"roots": len(shifts), "max_shift": max(shifts), "median_shift": float(np.median(shifts)),
               "max_residual_at_truth_position": max(res0), "max_residual_after": max(res1), "worst": worst}
        out["sets"][case] = row
        print(f"{case}: {row['roots']} roots, max shift {row['max_shift']:.2e}\" (median {row['median_shift']:.1e}), "
              f"max residual at truth position {row['max_residual_at_truth_position']:.1e}\", after {row['max_residual_after']:.1e}\"; "
              f"worst {worst['label']} mu {worst['mu']:.3g}", flush=True)
    (R.OUT / "truth_vs_library_phase3.json").write_text(json.dumps(out, indent=1))
    R.progress(f"[{commit}] truth vs current library (tuning sets): " + "; ".join(
        f"{k} max shift {v['max_shift']:.1e}\" ({v['roots']} roots)" for k, v in out["sets"].items()))


if __name__ == "__main__":
    main()
