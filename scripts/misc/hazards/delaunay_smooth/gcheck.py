"""The gradient against central differences, and the time of a value and of a gradient."""

import time
from dcommon import *

ll, phys, names, _ = dbuild(os.environ.get("MESH", "DelaunayNN"), True)
u = np.array(json.load(open("models.json" if LENS == 1 else f"models_L{LENS}.json"))[1])
f = jax.jit(ll)
g = jax.jit(jax.value_and_grad(ll))
v, G = g(jnp.asarray(u))
G = np.asarray(G)
fd = []
for k in range(len(u)):
    e = np.zeros(len(u))
    h = 1e-6
    e[k] = h
    fd.append(float(f(jnp.asarray(u + e)) - f(jnp.asarray(u - e))) / 2 / h)
T = lambda F: min(
    (lambda t: (jax.block_until_ready(F(jnp.asarray(u))), time.time() - t)[1])(time.time())
    for _ in range(6)
)
print(
    "TIME",
    LENS,
    os.environ.get("MESH", "DelaunayNN") + LABEL,
    "ll %.3f" % float(v),
    "worst relative difference %.1e" % np.max(np.abs(G - fd) / (1 + np.abs(fd))),
    "gradient",
    np.round(G, 2),
    "| value %.2f s, gradient %.2f s" % (T(f), T(g)),
)
