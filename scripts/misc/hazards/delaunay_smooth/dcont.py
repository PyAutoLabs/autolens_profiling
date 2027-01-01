"""Diagnostic, not part of the count: goes on from the end of the starts of dopt.py which ran out of evaluations. python dcont.py <mesh> smooth 2,3"""

import sys
import json
import glob
from gcommon import *
from scipy.optimize import minimize
from dcommon import *

mesh, arm = sys.argv[1:3]
S = [int(x) for x in sys.argv[3].split(",")]
ll, phys, names, _ = dbuild(mesh, True)
arm = mesh + "_" + arm + LABEL
K = len(names)


def lp(z):
    u = jax.nn.sigmoid(z)
    return ll(u) + jnp.sum(jax.nn.log_sigmoid(z) + jax.nn.log_sigmoid(-z))


g = jax.jit(jax.value_and_grad(lp))
n = [0]
out = []
R = {
    r["start"]: r
    for p in glob.glob(f"opt_{glob.escape(arm)}_[0-9]*.json")
    for r in json.load(open(p))["runs"]
}
for i in S:
    n[0] = 0

    def f(z):
        n[0] += 1
        v, gr = g(jnp.asarray(z))
        v = float(v)
        gr = np.asarray(gr)
        return (-v, -gr) if np.isfinite(v) and np.isfinite(gr).all() else (1e10, np.zeros(K))

    r = minimize(
        f, np.array(R[i]["z"]), jac=True, method="L-BFGS-B", options=dict(maxiter=400, maxfun=400)
    )
    u = 1 / (1 + np.exp(-r.x))
    out.append(
        dict(
            start=i,
            before=R[i]["lp"],
            lp=-float(r.fun),
            calls=n[0],
            message=str(r.message),
            z=r.x.tolist(),
            grad=float(np.abs(r.jac).max()),
        )
    )
    json.dump(out, open(f"cont_{arm}_{sys.argv[3].replace(',', '-')}.json", "w"))
    print(
        "cont",
        LABEL,
        i,
        "%.1f > %.1f" % (R[i]["lp"], -r.fun),
        n[0],
        r.message,
        np.round(u, 3),
        flush=True,
    )
