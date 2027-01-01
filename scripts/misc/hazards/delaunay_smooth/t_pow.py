import os
import json
import jax

jax.config.update("jax_enable_x64", True)
import numpy as np
import jax.numpy as jnp
from variants import *
import inspect

P = jnp.asarray(np.random.default_rng(1).uniform(-1, 1, (60, 2)))
s = jnp.asarray(np.random.default_rng(2).normal(size=60))
k = int(np.argmin(np.sum(np.array(P) ** 2, 1)))
sig = inspect.signature(
    sibson.jax_delaunay_nn if not VARIANT.get("power") else jax_delaunay_nn
).parameters
kw = {
    n: v
    for n, v in dict(areas_factor=0.5, split_areas="distance", outside_hull="edge").items()
    if n in sig
}


def f(t, a):
    o = sibson.jax_delaunay_nn(P, (P[k] + t * jnp.array([jnp.cos(a), jnp.sin(a)]))[None], **kw)
    return jnp.sum(o[4][0] * jnp.where(o[2][0] >= 0, s[o[2][0]], 0))


g = jax.grad(f)
print(
    "POW",
    VARIANT,
    "slope just before and after a mesh point",
    [(round(float(g(-e, 0.3)), 5), round(float(g(e, 0.3)), 5)) for e in (1e-2, 1e-3, 1e-4, 1e-6)],
    "value",
    float(f(1e-9, 0.3)) - float(s[k]),
)
