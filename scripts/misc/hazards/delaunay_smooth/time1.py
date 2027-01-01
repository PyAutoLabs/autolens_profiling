"""Time of a value and of a gradient at one model: python time1.py <mesh or RTU>. Median of 7 after compiling, idle machine."""

import time
import sys
from dcommon import *

mesh = sys.argv[1]
ll, *_ = dbuild(mesh, True)
u = jnp.asarray(json.load(open("models.json" if LENS == 1 else f"models_L{LENS}.json"))[1])
f = jax.jit(ll)
g = jax.jit(jax.value_and_grad(ll))


def T(F):
    jax.block_until_ready(F(u))
    t = []
    for _ in range(7):
        a = time.time()
        jax.block_until_ready(F(u))
        t.append(time.time() - a)
    return np.median(t), min(t)


print(
    "TIME lens %d %s value %.3f (min %.3f) gradient %.3f (min %.3f)"
    % (
        LENS,
        mesh
        + ("" if mesh == "RTU" else LABEL)
        + SUFFIX
        + ("_dense" if os.environ.get("DENSE") else ""),
        *T(f),
        *T(g),
    ),
    flush=True,
)
