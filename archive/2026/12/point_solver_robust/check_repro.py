"""Phase 3, part A: does every entry point regenerate the problems the truth files were computed for?

usage: python check_repro.py [--sets a,b,...] [--jax-first] [--raw] [--out path.json]

For each grid set: regenerate the problems (``cases.get_problems`` for the five tuning sets,
``cases_targeted.get_targeted`` for the rest) and compare every source position with the truth file
(max |beta - beta_truth|, count above 1e-9", labels missing from either side). The builders are raw
(freezing to the truth betas happens in the loaders, truth.freeze_sources), so this measures the raw
regeneration and can be compared across library versions (prepend an old autogalaxy to PYTHONPATH).
``--raw`` is a no-op kept for the command lines in the progress log. ``--jax-first`` imports solver_certified_jax (jax_enable_x64)
before anything else, to test import-order dependence. Wild sets (``wild_*``) are written as betas to
``--out`` for a cross-version diff (no truth file exists for them).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--sets", default="open_fold_galaxy,open_fold_cluster")
ap.add_argument("--jax-first", action="store_true")
ap.add_argument("--raw", action="store_true")
ap.add_argument("--out", default=None)
args = ap.parse_args()

if args.jax_first:
    import solver_certified_jax  # noqa: F401  (sets jax_enable_x64 before numpy/autolens are used)
if args.raw:
    os.environ["PSR_RAW_OPEN_FOLD"] = "1"

import numpy as np  # noqa: E402

import autogalaxy as ag  # noqa: E402
import cases as cs  # noqa: E402
import cases_targeted as ct  # noqa: E402
import truth as tr  # noqa: E402

TUNING = ("galaxy", "galaxy_subhalo", "simple", "viz_cluster", "pandora")
print(f"autogalaxy from {os.path.dirname(ag.__file__)}; jax_first={args.jax_first} raw={args.raw}", flush=True)
try:
    import jax
    print(f"jax_enable_x64 = {jax.config.jax_enable_x64}", flush=True)
except Exception:
    pass

out = {"autogalaxy": os.path.dirname(ag.__file__), "jax_first": args.jax_first, "raw": args.raw, "sets": {}}
for case in args.sets.split(","):
    t0 = time.time()
    if case.startswith("wild_"):
        import cases_wild as W
        probs = W.get_wild(case)
        out["sets"][case] = {"betas": {p.label: [float(v) for v in p.beta] for p in probs}}
        print(f"{case}: {len(probs)} problems generated ({time.time() - t0:.0f}s)", flush=True)
        continue
    probs = cs.get_problems(case, n=cs.DEFAULT_COUNTS[case]) if case in TUNING else ct.get_targeted(case)
    truth = tr.load_truth(case)["problems"]
    keys = {p.truth_key for p in probs}
    missing_truth = sorted(keys - set(truth))
    extra_truth = sorted(set(truth) - keys)
    diffs = {p.label: float(np.abs(np.asarray(truth[p.truth_key]["beta"]) - p.beta).max())
             for p in probs if p.truth_key in truth}
    bad = sorted(k for k, v in diffs.items() if v > 1e-9)
    row = {"generated": len(probs), "in_truth": len(diffs), "missing_from_truth": len(missing_truth),
           "truth_not_generated": len(extra_truth), "max_diff": max(diffs.values()) if diffs else None,
           "n_diff_gt_1e-9": len(bad), "bad_examples": bad[:3],
           "diff_quantiles": [float(q) for q in np.quantile(list(diffs.values()), [0.5, 0.9, 1.0])] if diffs else None,
           "betas": {p.label: [float(v) for v in p.beta] for p in probs}}
    out["sets"][case] = row
    print(f"{case}: generated {len(probs)}, in truth {len(diffs)}, missing from truth {len(missing_truth)}, "
          f"truth not generated {len(extra_truth)}, max |dbeta| {row['max_diff']:.3g}, >1e-9: {len(bad)} "
          f"({time.time() - t0:.0f}s)", flush=True)

if args.out:
    with open(args.out, "w") as f:
        json.dump(out, f)
