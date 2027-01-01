"""Best score of an arm, and its starts within 1 of it."""

import json
import glob
import re

A = {}
for p in glob.glob("opt_*.json"):
    o = json.load(open(p))
    A.setdefault(re.sub(r"^opt_|_[0-9-]+\.json$|\.json$", "", p), []).extend(o["runs"])
for a, R in sorted(A.items()):
    L = [r["lp"] for r in R]
    b = max(L)
    print(
        a,
        "best %.1f" % b,
        "within 1: %d of %d" % (sum(b - l < 1 for l in L), len(L)),
        "calls %d" % (sum(r["calls"] for r in R) / len(R)),
        sorted(round(l) for l in L)[::-1],
    )
