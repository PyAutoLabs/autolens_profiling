import time
from dcommon import *

P = jnp.asarray(np.random.default_rng(3).normal(size=(50, 2)))
G = slopes_from(P)
s = 1.3 + P @ jnp.array([0.7, -0.4])
print("NODAL slope error", float(abs(G @ s - jnp.array([0.7, -0.4])[:, None]).max()))
ll, phys, names, _ = dbuild("DelaunayNN", True)
f = jax.jit(jax.value_and_grad(lambda z: ll(jax.nn.sigmoid(z))))
z = jnp.asarray(
    json.load(open("chain_DelaunayNN_smooth+voronoi+edge+regmatern+scale0.1_snr_0.json"))["runs"][
        -1
    ]["z"]
)
v, g = f(z)
t = time.time()
v, g = f(z)
v, g = f(z + 1e-9)
print(
    "NODAL",
    VARIANT,
    "dense" if os.environ.get("DENSE") else "",
    "%.5f" % float(v),
    "time %.2f" % ((time.time() - t) / 2),
    flush=True,
)
h = 1e-6
u = jnp.asarray(np.random.default_rng(0).normal(size=len(z)))
print(
    "NODAL slope %.4f difference %.4f"
    % (float(g @ u), float((f(z + h * u)[0] - f(z - h * u)[0]) / 2 / h)),
    flush=True,
)
