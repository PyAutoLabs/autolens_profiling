import sys
import json
import glob
from gcommon import *
from dcommon import *

mesh, arm = sys.argv[1:3]
W = [int(x) for x in sys.argv[3].split(":")] if len(sys.argv) > 3 else [0, 32]
PART = "" if len(sys.argv) < 4 else "_%d-%d" % tuple(W)
ll, phys, names, _ = dbuild(mesh, arm == "smooth")
arm = mesh + "_" + arm + LABEL
K = len(names)


def lp(z):
    u = jax.nn.sigmoid(z)
    return ll(u) + jnp.sum(jax.nn.log_sigmoid(z) + jax.nn.log_sigmoid(-z))


g = jax.jit(jax.value_and_grad(lp))


def vg(z):
    v, gr = g(jnp.asarray(z))
    return float(v), np.asarray(gr)


runs = [
    r
    for r in sum(
        (
            json.load(open(p))["runs"]
            for p in glob.glob(f"opt_{glob.escape(arm)}_*.json")
            + glob.glob(f"opt_{glob.escape(arm)}.json")
        ),
        [],
    )
    if r["z"]
]
b = max(runs, key=lambda r: r["lp"])
z0 = np.array(b["z"])
OWN = os.environ.get("METRIC") == "own"
M = np.load(f"metric2_{arm}.npz" if OWN else "metric.npz")
C, w = M["C"], M["w"]  # metric.py (shared) or metric2.py (own)
rng = np.random.default_rng(11)
E0 = rng.normal(size=(32, K))
P0 = rng.normal(size=(32, K))
out = []
for i in range(*W):
    s = z0 + C @ E0[i]
    v0, g0 = vg(s)
    for eps in (0.4, 0.2, 0.1):
        q = np.zeros(K)
        p = P0[i].copy()
        gr = C.T @ g0
        h0 = -v0 + 0.5 * p @ p
        dH = []
        for _ in range(8):
            p = p + 0.5 * eps * gr
            q = q + eps * p
            v, gg = vg(s + C @ q)
            gr = C.T @ gg
            p = p + 0.5 * eps * gr
            dH.append(-v + 0.5 * p @ p - h0)
            if not np.isfinite(dH[-1]):
                break
        out.append(dict(draw=i, eps=eps, lp0=v0, dH=[float(x) for x in dH]))
    json.dump(
        dict(arm=arm, best=b["lp"], eig=w.tolist(), runs=out),
        open(f"hmc{2 if OWN else ''}_{arm}{PART}.json", "w"),
    )
    print(i, round(v0 - b["lp"], 1), [round(o["dH"][-1], 3) for o in out[-3:]], flush=True)
