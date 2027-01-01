import sys
import json
from gcommon import *
from scipy.optimize import minimize
import optax
from dcommon import *

mesh, arm = sys.argv[1:3]
S = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else range(12)
PART = "" if len(sys.argv) < 4 else "_" + sys.argv[3].replace(",", "-")
ll, phys, names, (A, B, lg) = dbuild(mesh, arm == "smooth")
arm = mesh + "_" + arm + ("" if mesh == "RTU" else LABEL) + SUFFIX
K = len(names)


def lp(z):
    u = jax.nn.sigmoid(z)
    return ll(u) + jnp.sum(jax.nn.log_sigmoid(z) + jax.nn.log_sigmoid(-z))


g = jax.jit(jax.value_and_grad(lp))
n = [0]


def vg(z):
    n[0] += 1
    v, gr = g(jnp.asarray(z))
    return float(v), np.asarray(gr)


F_ = f"opt_{arm}{PART}.json"
U = np.random.default_rng(7).uniform(0.15, 0.85, (12, K))
Z = np.log(U / (1 - U))
out = json.load(open(F_))["runs"] if __import__("os").path.exists(F_) else []


def save():
    json.dump(dict(arm=arm, names=names, runs=out), open(f"opt_{arm}{PART}.json", "w"), indent=1)


for i, z0 in enumerate(Z):
    if i not in S or any(r["start"] == i for r in out):
        continue
    n[0] = 0
    t = time.time()
    bad = [0]

    def f(z):
        v, gr = vg(z)
        if not (np.isfinite(v) and np.isfinite(gr).all()):
            bad[0] += 1
            return 1e10, np.zeros(K)
        return -v, -gr

    r = minimize(f, z0, jac=True, method="L-BFGS-B", options=dict(maxiter=150, maxfun=200))
    out.append(
        dict(
            opt="lbfgs",
            start=i,
            lp=-float(r.fun),
            calls=n[0],
            nit=int(r.nit),
            message=str(r.message),
            bad=bad[0],
            z=r.x.tolist(),
            s=time.time() - t,
        )
    )
    save()
    print(out[-1]["opt"], i, round(out[-1]["lp"], 3), n[0], r.message, flush=True)
