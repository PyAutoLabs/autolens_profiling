"""Does Delaunay reach its best model from the lens model of the MGE fit? MGE=1 LENS=.. (the options of the arm) python mgeclimb.py DelaunayNN <up file of the arm>
Start 1: the MGE mass with the regularization at the middle of its priors. Start 2: the best model known, for comparison. Both with the adapt image of the MGE fit."""

import sys
import time
from dcommon import *
from scipy.optimize import minimize

mesh = sys.argv[1]
ll, phys, names, (A, B, lg) = dbuild(mesh, True)
arm = mesh + "_smooth" + LABEL + SUFFIX
g = jax.jit(
    jax.value_and_grad(
        lambda z: ll(jax.nn.sigmoid(z)) + jnp.sum(jax.nn.log_sigmoid(z) + jax.nn.log_sigmoid(-z))
    )
)


def f(z):
    v, w = g(jnp.asarray(z))
    return -float(v), -np.asarray(w)


mass = (
    np.array([TRUTH["einstein_radius"], *TRUTH["ell_comps"], *SHEAR])
    if LENS in REAL
    else np.load(f"mge{LENS}.npz")["mass"]
)
print("order", names)
order = ["einstein_radius", "ell_comps_0", "ell_comps_1", "gamma_1", "gamma_2"]
K = [names.index(n) for n in order]
u1 = np.full(len(names), 0.5)
u1[K] = (mass - A[K]) / (B[K] - A[K])
q = json.load(open(sys.argv[2]))
u2 = 1 / (1 + np.exp(-np.array(q["z"])))
if LENS in REAL:  # the priors are around the MGE fit now: the same physical mass as before
    W = np.array([0.1, 0.125, 0.15, 0.075, 0.075])
    Z = np.load(f"adapt{LENS}.npz")["mass"]
    x = Z[[2, 3, 4, 5, 6]] - W + 2 * W * u2[K]
    u2[K] = (x - A[K]) / (B[K] - A[K])
out = {}
for n, u in (("mge", u1), ("best", u2)):
    u = np.clip(u, 0.01, 0.99)
    z = np.log(u / (1 - u))
    t = time.time()
    m = minimize(f, z, jac=True, method="L-BFGS-B", options=dict(maxfun=200))
    p = np.asarray(phys(jax.nn.sigmoid(jnp.asarray(m.x))))
    out[n] = dict(
        lp0=-f(z)[0],
        lp=-float(m.fun),
        z=m.x.tolist(),
        calls=int(m.nfev),
        msg=str(m.message),
        phys=p.tolist(),
    )
    print(
        "MGECLIMB",
        arm,
        "from",
        n,
        "%.1f -> %.1f" % (out[n]["lp0"], out[n]["lp"]),
        m.nfev,
        "calls %.0f s" % (time.time() - t),
        str(m.message)[:34],
        "mass start",
        np.round(np.asarray(phys(jnp.asarray(u)))[K], 4),
        "end",
        np.round(p[K], 4),
        flush=True,
    )
    json.dump(out, open(f"mgeclimb_{arm}.json", "w"), indent=1)
