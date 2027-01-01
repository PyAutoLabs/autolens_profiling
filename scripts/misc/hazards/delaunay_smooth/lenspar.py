"""Lens parameters of the finished chains, in physical units: mean, sd, and the distance to RTU's in units of the combined sd. python lenspar.py <lens> <suffix>"""

import sys
import json
import glob
import re
import numpy as np
from dcommon import *

_, phys, names, (A, B, lg) = build(True)
K = [
    k
    for k, n in enumerate(names)
    if n in ("einstein_radius", "ell_comps_0", "ell_comps_1", "gamma_1", "gamma_2")
]


def load(arm):
    X = []
    for p in sorted(glob.glob(f"chain_{glob.escape(arm)}_[0-9].json")):
        R = json.load(open(p))["runs"]
        d = [r["z"] for r in R if not r["warm"]]
        if len(d) == 50:
            X.append(1 / (1 + np.exp(-np.array(d))))
    return np.array([np.concatenate(X)[:, k] * (B[k] - A[k]) + A[k] for k in K]).T, len(X)


ref = None
for arm in sys.argv[1:]:
    x, n = load(arm)
    m, s = x.mean(0), x.std(0)
    if ref is None:
        ref = (m, s)
    print(
        "PAR",
        arm,
        n,
        "chains",
        *[
            "%s %.4f+-%.4f (%+.1f)" % (names[k], a, b, (a - c) / np.hypot(b, e))
            for k, a, b, c, e in zip(K, m, s, *ref)
        ],
        flush=True,
    )
