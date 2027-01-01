"""Scores chain.py by the rules in the PyAutoMind prompt: step at an acceptance of 0.8 in units of the tuned metric, and agreement of the two chains."""

import json
import glob
import re
import numpy as np
from statistics import NormalDist

q = NormalDist().inv_cdf
A = {}
for p in sorted(glob.glob("chain_*.json")):
    o = json.load(open(p))
    m = re.match(r"chain_(.*)_(\d)\.json", p)
    d = [r for r in o["runs"] if not r["warm"]]
    w = [r for r in o["runs"] if r["warm"]]
    if not d:
        continue
    a = np.mean([r["accept"] for r in d])
    Z = np.array([r["z"] for r in d])
    s = o["step"] * (q(0.4) / q(min(max(a, 1e-4), 0.9999) / 2)) ** 0.5
    A.setdefault(m[1], {})[int(m[2])] = dict(
        s=s,
        step=o["step"],
        a=a,
        Z=Z,
        lp=np.median([r["lp"] for r in d]),
        hi=max(r["lp"] for r in o["runs"]),
        best=o["best"],
        n=len(d),
        moved=len({tuple(r["z"]) for r in d}),
        names=o["names"],
        C=np.array(o["C"]),
        sd=Z.std(0),
    )
for k, c in A.items():
    print("\n" + k)
    for i, r in c.items():
        print(
            "  chain %d n %d step %.4f acc %.2f SCORE %.3f  lp median %.1f highest %.1f best model %.1f  distinct %d"
            % (i, r["n"], r["step"], r["a"], r["s"], r["lp"], r["hi"], r["best"], r["moved"])
        )
    if len(c) > 1:
        r = list(c.values())
        m = np.array([x["Z"].mean(0) for x in r])
        sd = np.sqrt(np.mean([x["sd"] ** 2 for x in r], axis=0))
        print(
            "  mean score %.3f of %d" % (np.mean([x["s"] for x in r]), len(r)),
            " |largest difference of the means| / sd:",
            dict(zip(r[0]["names"], np.round(np.ptp(m, axis=0) / sd, 1).tolist())),
        )
