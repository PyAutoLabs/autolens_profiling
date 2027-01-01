"""The library's option pixel_signals="image" against the trial VARIANT {"signal":"image"}: value and slope at two models."""

from dcommon import *

ll, phys, names, _ = dbuild("DelaunayNN", True)
g = jax.jit(jax.value_and_grad(ll))
for u in json.load(open("models.json" if LENS == 1 else f"models_L{LENS}.json")):
    v, d = g(jnp.asarray(u))
    print("LIB", LENS, LABEL, "%.9f" % float(v), np.round(np.asarray(d), 5).tolist(), flush=True)
