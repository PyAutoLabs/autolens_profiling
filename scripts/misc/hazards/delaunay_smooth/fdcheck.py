"""Is the gradient right? Central differences along two random directions, for several steps, at the model of the list and beside it.
A wrong gradient gives a difference which stays the same for every step; rounding falls with the step as 1/h, a kink depends on the place."""

import sys
from dcommon import *

mesh = sys.argv[1]
ll, *_ = dbuild(mesh, True)
u0 = np.array(json.load(open("models.json" if LENS == 1 else f"models_L{LENS}.json"))[1])
f = jax.jit(ll)
g = jax.jit(jax.value_and_grad(ll))
rng = np.random.default_rng(5)
for i in range(4):
    u = u0 + (0 if i == 0 else 1e-3 * rng.normal(size=8) * np.r_[1, 1, 0.2, 1, 1, 1, 1, 1])
    G = np.asarray(g(jnp.asarray(u))[1])
    w = rng.normal(size=8) * np.r_[1, 1, 0.1, 1, 1, 1, 1, 1]
    w /= np.linalg.norm(w)
    F = lambda h: (float(f(jnp.asarray(u + h * w))) - float(f(jnp.asarray(u - h * w)))) / 2 / h
    print(
        "FD",
        LENS,
        mesh,
        i,
        "gradient %.4f" % (G @ w),
        "difference for h = 1e-4..1e-7:",
        ["%.4f" % (F(h) - G @ w) for h in (1e-4, 1e-5, 1e-6, 1e-7)],
        flush=True,
    )
