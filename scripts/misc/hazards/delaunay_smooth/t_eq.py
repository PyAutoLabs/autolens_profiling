import sys
from dcommon import *

ll, phys, names, _ = dbuild(sys.argv[1] if len(sys.argv) > 1 else "DelaunayNN", True)
f = jax.jit(ll)
R = json.load(open("models.json" if LENS == 1 else f"models_L{LENS}.json"))
print(
    "EQ",
    LENS,
    "DENSE" if os.environ.get("DENSE") else "sparse",
    *["%.7f" % float(f(jnp.asarray(R[1]) * q + 0.5 * (1 - q))) for q in (1, 0.99, 0.97)],
    flush=True,
)
