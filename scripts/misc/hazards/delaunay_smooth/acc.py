"""Mean acceptance of the trajectories per step size, and the difference to a first file with a 95 % bootstrap interval over the draws."""

import json
import sys
import glob
import numpy as np


def load(p):
    R = [
        r
        for q in glob.glob(glob.escape(p) if glob.glob(glob.escape(p)) else p)
        for r in json.load(open(q))["runs"]
    ]
    o = {}
    for r in R:
        dH = r["dH"][-1]
        o[(r["draw"], r["eps"])] = (
            np.exp(min(0.0, -dH)) if np.isfinite(dH) and len(r["dH"]) == 8 else 0.0
        )
    return o


base = None
rng = np.random.default_rng(0)
for p in sys.argv[1:]:
    a = load(p)
    line = []
    for e in (0.4, 0.2, 0.1):
        k = sorted(d for d, x in a if x == e)
        v = np.array([a[(d, e)] for d in k])
        t = "%.2f" % v.mean()
        if base:
            q = [d for d in k if (d, e) in base]
            x = np.array([a[(d, e)] - base[(d, e)] for d in q])
            b = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
            t += " (%+.2f, %.2f to %.2f)" % (x.mean(), *np.percentile(b, [2.5, 97.5]))
        line.append(t)
    print(p.split("/")[-1], len(k), "draws |", " | ".join(line))
    base = base or a
