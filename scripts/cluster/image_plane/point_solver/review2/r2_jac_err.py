"""review2: accuracy of the solver's Jacobian (jax.jacfwd through nfw_elliptical_jac.nfw_frame_j, jitted+vmapped) vs my
reference D alpha (6th-order central differences of r2_ref.closed_alpha at 60 digits). Reports the worst
||J - J_ref|| / max(||J_ref||, 1) and the worst error in det(I - J) relative to max(|det|, 1e-3) (mu = 1/det)."""

import sys, math, time
import numpy as np

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).resolve().parents[1])
)  # harness (autolens_profiling)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import _paths  # noqa: E402,F401  (prototype/ on sys.path)
import jax, jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
import nfw_elliptical_jac as NJ
import r2_ref as R

rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
n = int(sys.argv[2]) if len(sys.argv) > 2 else 100


def frame(v, q):
    ax, ay = NJ.nfw_frame_j(v[0], v[1], q)
    return jnp.stack([ax, ay])


Jf = jax.jit(jax.vmap(jax.jacfwd(frame), in_axes=(0, 0)))

pts = []
for _ in range(n):
    q = float(
        rng.choice(
            [
                0.2,
                0.2 * (1 + 1e-12),
                rng.uniform(0.2, 0.3),
                rng.uniform(0.2, 1),
                1 - 10 ** rng.uniform(-14, -1),
            ]
        )
    )
    e = math.sqrt((1 - q) * (1 + q))
    d = 10 ** rng.uniform(-10, -0.5)
    p = rng.uniform(0, 2 * np.pi)
    pts.append(("focus", q, e * rng.choice([-1, 1]) + d * math.cos(p), d * math.sin(p)))
    for xit, nm in (
        (2.0, "xi2"),
        (1.0, "xi1"),
        (0.995, "sw"),
        (math.sqrt(1 - 0.3), "gser_lo"),
        (math.sqrt(1.3), "gser_hi"),
    ):
        xi = xit * (1 + rng.normal(0, 2e-3))
        p = rng.uniform(0, 2 * np.pi)
        pts.append((nm, q, xi * math.cos(p), q * xi * math.sin(p)))
    t = 10 ** rng.uniform(-12, -1)
    p = rng.uniform(0, 2 * np.pi)
    pts.append(("small", q, t * math.cos(p), t * math.sin(p)))
    t = 10 ** rng.uniform(-1, 0.5)
    pts.append(("axis_x", q, t * rng.choice([-1, 1]), t * 10 ** rng.uniform(-12, -2)))
    pts.append(("axis_y", q, t * 10 ** rng.uniform(-12, -2), q * t * rng.choice([-1, 1])))
    t = 10 ** rng.uniform(0.3, 4)
    p = rng.uniform(0, 2 * np.pi)
    pts.append(("far", q, t * math.cos(p), t * math.sin(p)))

V = jnp.asarray([[x, y] for _, _, x, y in pts])
Q = jnp.asarray([q for _, q, _, _ in pts])
J = np.asarray(Jf(V, Q))
worst = {}
t0 = time.time()
for i, (nm, q, x, y) in enumerate(pts):
    Jr = np.array([[float(v) for v in row] for row in R.jac_fd(x, y, q, dps=60)])
    err = np.abs(J[i] - Jr).max() / max(np.abs(Jr).max(), 1.0)
    dt = np.linalg.det(np.eye(2) - J[i])
    dtr = np.linalg.det(np.eye(2) - Jr)
    derr = abs(dt - dtr) / max(abs(dtr), 1e-3)
    w = worst.get(nm, (0, 0, None))
    if err > w[0] or derr > w[1]:
        worst[nm] = (max(err, w[0]), max(derr, w[1]), (q, x, y) if err > w[0] else w[2])
for nm, w in worst.items():
    print(f"{nm:8s} worst rel J err {w[0]:.3e}  worst det err {w[1]:.3e}  at {w[2]}")
print(f"{time.time() - t0:.0f} s")
