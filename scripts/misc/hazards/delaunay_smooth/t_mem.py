import time
import resource
from dcommon import *

G = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
ll, phys, names, _ = dbuild("DelaunayNN", True)
a = G()
u = jnp.asarray(json.load(open("models.json" if LENS == 1 else f"models_L{LENS}.json"))[1])
g = jax.jit(jax.value_and_grad(ll))
t = time.time()
c = g.lower(u).compile()
b = G()
v, d = jax.block_until_ready(c(u))
e = G()
t2 = time.time()
for _ in range(3):
    v, d = jax.block_until_ready(c(u))
print(
    "MEM",
    LABEL + SUFFIX,
    "DENSE" if os.environ.get("DENSE") else "sparse",
    "peak GB: set-up %.1f compiled %.1f run %.1f" % (a, b, e),
    "compile %.0f s, gradient %.2f s" % (t2 - t, (time.time() - t2) / 3),
    "value %.6f slope %.6f" % (float(v), float(jnp.sum(d))),
    flush=True,
)
