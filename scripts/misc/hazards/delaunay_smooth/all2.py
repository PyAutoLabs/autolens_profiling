"""Trajectories with each arm's own curvature: acceptance and exp(-|dH|), differences with 95 % bootstrap intervals."""

import glob
import json
import numpy as np
import os

A = {
    "default": "DelaunayNN_smooth",
    "V1": "DelaunayNN_smooth+voronoi+edge",
    "V.7": "DelaunayNN_smooth+voronoi+edge+0.338",
    "D1": "DelaunayNN_smooth+distance+edge+0.714",
    "D.7": "DelaunayNN_smooth+distance+edge",
    "ringvor": "DelaunayNN_smooth+voronoi+edge+ring1.1",
    "ringstiff": "DelaunayNN_smooth+voronoi+edge+ring1.1+regstiff",
    "mat": "DelaunayNN_smooth+voronoi+edge+regmatern+scale0.1",
    "knn": "KNearestNeighbor_smooth+1.0+regmatern+scale0.1",
}
rng = np.random.default_rng(0)
U = {}
W = {}
for k, a in A.items():
    R = [
        r for q in glob.glob(f"hmc2_{glob.escape(a)}_*-*.json") for r in json.load(open(q))["runs"]
    ]
    if len(R) < 96:
        continue
    f = lambda r, g: (
        np.exp(g(-r["dH"][-1])) if len(r["dH"]) == 8 and np.isfinite(r["dH"][-1]) else 0.0
    )
    U[k] = {
        e: np.array(
            [f(r, lambda x: min(0, x)) for r in sorted(R, key=lambda r: r["draw"]) if r["eps"] == e]
        )
        for e in (0.4, 0.2, 0.1)
    }
    W[k] = {
        e: np.array(
            [f(r, lambda x: -abs(x)) for r in sorted(R, key=lambda r: r["draw"]) if r["eps"] == e]
        )
        for e in (0.4, 0.2, 0.1)
    }
    print(
        "%-10s" % k,
        " ".join("%.2f" % U[k][e].mean() for e in U[k]),
        "| exp(-|dH|)",
        " ".join("%.2f" % W[k][e].mean() for e in U[k]),
    )
I = rng.integers(0, 32, (10000, 32))
s = lambda x: "%+.2f (%.2f to %.2f)" % (x.mean(), *np.percentile(x[I].mean(1), [2.5, 97.5]))


def show(n, F):
    print(
        "%-28s" % n,
        " | ".join(s(F(U, e)) for e in (0.4, 0.2, 0.1)),
        "| exp",
        " ".join("%+.2f" % F(W, e).mean() for e in (0.4, 0.2, 0.1)),
    )


if all(k in U for k in ("V1", "V.7", "D1", "D.7")):
    show(
        "small - default size",
        lambda X, e: (X["V.7"][e] + X["D.7"][e] - X["V1"][e] - X["D1"][e]) / 2,
    )
    show(
        "distance - voronoi", lambda X, e: (X["D1"][e] + X["D.7"][e] - X["V1"][e] - X["V.7"][e]) / 2
    )
for k in U:
    if k != "default" and "default" in U:
        show(k + " - default", lambda X, e, k=k: X[k][e] - X["default"][e])
