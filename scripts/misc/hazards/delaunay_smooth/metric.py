"""The metric of all trajectories: the curvature of `distance` + `edge` at its best model, as in the stored hmc_NNfix."""

from dcommon import *

ll, phys, names, _ = dbuild("DelaunayNN", True)
K = len(names)


def lp(z):
    u = jax.nn.sigmoid(z)
    return ll(u) + jnp.sum(jax.nn.log_sigmoid(z) + jax.nn.log_sigmoid(-z))


g = jax.jit(jax.grad(lp))
rs = [
    r for i in (0, 1) for r in json.load(open("results/" + f"opt_NN_power4+edge_{i}.json"))["runs"]
]
z0 = np.array(max(rs, key=lambda r: r["lp"])["z"])
H = np.zeros((K, K))
for k in range(K):
    e = np.zeros(K)
    e[k] = 0.01
    H[:, k] = (np.asarray(g(jnp.asarray(z0 + e))) - np.asarray(g(jnp.asarray(z0 - e)))) / 0.02
H = (H + H.T) / 2
w, V = np.linalg.eigh(-H)
np.savez("metric.npz", C=V / np.sqrt(np.clip(w, 1.0, None)), w=w)
print(np.round(w, 1))
