"""The own curvature of an arm at its best model, from gradients half a standard deviation to each side, so that single
jumps and kinks average out. A negative curvature counts with its size. Two passes, the first with the widths of metric.npz. python metric2.py <mesh> smooth"""

import sys
import json
import glob
from gcommon import *
from dcommon import *

mesh, arm = sys.argv[1:3]
ll, phys, names, _ = dbuild(mesh, arm == "smooth")
arm = mesh + "_" + arm + LABEL
K = len(names)


def lp(z):
    u = jax.nn.sigmoid(z)
    return ll(u) + jnp.sum(jax.nn.log_sigmoid(z) + jax.nn.log_sigmoid(-z))


g = jax.jit(jax.grad(lp))
runs = [
    r
    for p in glob.glob(f"opt_{glob.escape(arm)}_*.json") + glob.glob(f"opt_{glob.escape(arm)}.json")
    for r in json.load(open(p))["runs"]
    if r["z"]
]
z0 = np.array(max(runs, key=lambda r: r["lp"])["z"])
C = C0 = np.load("metric.npz")["C"]
h = 0.5
W = []
for n in range(2):
    A = np.array(
        [
            (
                C.T @ np.asarray(g(jnp.asarray(z0 - h * C[:, k])))
                - C.T @ np.asarray(g(jnp.asarray(z0 + h * C[:, k])))
            )
            / (2 * h)
            for k in range(K)
        ]
    )
    A = (A + A.T) / 2
    I = np.linalg.inv(C)
    w, V = np.linalg.eigh(I.T @ A @ I)
    C = V / np.sqrt(np.clip(np.abs(w), 1.0, None))
    W.append(w)
S = np.linalg.eigvalsh(C0.T @ (V * np.clip(np.abs(w), 1.0, None)) @ V.T @ C0)
np.savez(f"metric2_{arm}.npz", C=C, w=w, first=W[0], shared=S)
print(
    "METRIC2",
    LABEL or "default",
    "eigenvalues",
    np.round(w, 1),
    "| first pass",
    np.round(W[0], 1),
    "| in units of the shared curvature",
    np.round(S, 2),
    flush=True,
)
