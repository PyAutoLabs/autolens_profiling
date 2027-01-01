"""Do the arms stop at local optima? L-BFGS of one arm on the lens LENS from the best points of several arms.
python climb.py <mesh> <start>...  start = up file or chain file (its highest point). -> climb_<arm>.json"""

import sys
import json
import os
from dcommon import *
from scipy.optimize import minimize

mesh = sys.argv[1]
ll, phys, names, _ = dbuild(mesh, True)
arm = mesh + "_smooth" + ("" if mesh == "RTU" else LABEL) + SUFFIX
g = jax.jit(
    jax.value_and_grad(
        lambda z: ll(jax.nn.sigmoid(z)) + jnp.sum(jax.nn.log_sigmoid(z) + jax.nn.log_sigmoid(-z))
    )
)


def f(z):
    v, d = g(jnp.asarray(z))
    return -float(v), -np.asarray(d)


out = f"climb_{arm}.json"
D = json.load(open(out)) if os.path.exists(out) else {}
for s in sys.argv[2:]:
    if s in D:
        continue
    q = json.load(open(s))
    q = max(q["runs"], key=lambda r: r["lp"]) if "runs" in q else q
    m = minimize(f, np.array(q["z"]), jac=True, method="L-BFGS-B", options=dict(maxfun=150))
    D[s] = dict(
        lp0=-f(np.array(q["z"]))[0],
        lp=-float(m.fun),
        z=m.x.tolist(),
        nfev=int(m.nfev),
        msg=str(m.message),
    )
    json.dump(D, open(out, "w"))
    print(
        "CLIMB",
        arm,
        "from",
        s,
        "%.1f -> %.1f" % (D[s]["lp0"], D[s]["lp"]),
        m.nfev,
        m.message,
        np.round(m.x, 2),
        flush=True,
    )
if os.environ.get("SETUP"):  # the best of all climbs becomes the start of the chains
    b = max(D.values(), key=lambda r: r["lp"])
    json.dump(dict(lp=b["lp"], z=b["z"]), open(f"up_{arm}.json", "w"))
    print("UP", arm, b["lp"], flush=True)
