"""How the energy error of a trajectory of fixed length falls with the step. python order.py <mesh or RTU> smooth
From 12 draws of the finished chain 0 of the arm, with its own metric and the same momenta for every arm: length 2.4 in steps of 0.3, 0.15 and 0.075.
On a smooth likelihood the error of leapfrog falls 4 times per halving; what comes from kinks and ripple finer than the step falls more slowly."""

import sys
import json
import numpy as np
from dcommon import *
from kinks import KLABEL, KINK, switch

mesh = sys.argv[1]
ll, phys, names, _ = dbuild(mesh, True)
arm = mesh + "_smooth" + ("" if mesh == "RTU" else LABEL) + SUFFIX
if KINK:
    switch(build.a if mesh == "RTU" else dbuild.a)
g = jax.jit(
    jax.value_and_grad(
        lambda z: ll(jax.nn.sigmoid(z)) + jnp.sum(jax.nn.log_sigmoid(z) + jax.nn.log_sigmoid(-z))
    )
)


def vg(z):
    v, d = g(jnp.asarray(z))
    return float(v), np.asarray(d)


R = json.load(open(f"chain_{arm}_0.json"))
C = np.array(R["C"])
D = [r for r in R["runs"] if not r["warm"]]
rng = np.random.default_rng(7)
out = []
for i in np.linspace(0, len(D) - 1, 12).astype(int):
    p0 = rng.normal(size=len(C))
    z0 = np.array(D[i]["z"])
    v0, g0 = vg(z0)
    row = []
    for n in (8, 16, 32):
        e = 2.4 / n
        z, p, gg, v = z0.copy(), p0.copy(), g0, v0
        path = []
        for _ in range(n):
            p = p + 0.5 * e * C.T @ gg
            z = z + e * C @ p
            v, gg = vg(z)
            p = p + 0.5 * e * C.T @ gg
            path.append(-v + 0.5 * p @ p + v0 - 0.5 * p0 @ p0)
        row.append(
            dict(
                steps=n,
                dH=float(path[-1]),
                rms=float(np.sqrt(np.mean(np.square(path)))),
                end=z.tolist(),
            )
        )
    out.append(row)
    json.dump(out, open(f"order_{arm}{KLABEL}.json", "w"))
    print(
        "ORDER",
        arm + KLABEL,
        i,
        *["%+.3f" % r["dH"] for r in row],
        "along the path",
        *["%.3f" % r["rms"] for r in row],
        flush=True,
    )
m = np.median([[r["rms"] for r in row] for row in out], 0)
print(
    "ORDER-SUM",
    arm + KLABEL,
    "median rms error",
    np.round(m, 4),
    "fall per halving %.2f %.2f" % (m[0] / m[1], m[1] / m[2]),
    flush=True,
)
