"""review2: focused kernel-error search near the stable/plain switch xi = sqrt(1 - S_SW^2) ~ 0.99499 (and below)."""

import sys, math
import numpy as np

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).resolve().parents[1])
)  # harness (autolens_profiling)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import _paths  # noqa: E402,F401  (prototype/ on sys.path)
import jax, jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
import nfw_elliptical as NE, nfw_elliptical_bounds as NB, r2_ref as R

rng = np.random.default_rng(int(sys.argv[1]))
n = int(sys.argv[2])
T = dict(np.load(NB.TABLE_FILE))
qn = T["nfwe_q"]
lnq0 = math.log(qn[0])
dl = math.log(qn[1]) - lnq0
CA = lambda q: T["nfwe_a_up"][
    int(np.clip(math.floor((math.log(q) - lnq0) / dl), 0, len(qn) - 2)), 0
]
import nfw_elliptical_jac as NJ

_one = lambda a, b, qq: NJ.nfw_defl_j(
    jnp.zeros((1, 2)), qq[None], jnp.zeros(1), jnp.ones(1), jnp.ones(1), jnp.stack([b, a])[None]
)[0, 0]
_v = jax.jit(jax.vmap(_one))


def kern(a, b, qq):
    d = _v(a, b, qq)
    return d[:, 1], d[:, 0]


lo, hi = float(sys.argv[3]), float(sys.argv[4])
qmode = sys.argv[5]
if qmode == "near1":
    q = 1 - 10 ** rng.uniform(-16, -2, n)
else:
    q = rng.uniform(0.2, 1.0, n)
xi = rng.uniform(lo, hi, n)
p = rng.uniform(0, 2 * np.pi, n)
x, y = xi * np.cos(p), q * xi * np.sin(p)
kx, ky = (np.asarray(v) for v in kern(jnp.asarray(x), jnp.asarray(y), jnp.asarray(q)))
res = []
for i in range(n):
    ax, ay = R.closed_alpha(x[i], y[i], q[i], dps=50)
    res.append(
        math.hypot(kx[i] - float(ax), ky[i] - float(ay)) / (NB.NOISE_FACTOR * NB.EPS * CA(q[i]))
    )
res = np.array(res)
o = np.argsort(res)[::-1][:5]
for i in o:
    print(f"ratio {res[i]:.3f} q {q[i]!r} x {x[i]!r} y {y[i]!r} xi {xi[i]:.6f} phi {p[i]:.4f}")
print("quantiles 50/99/max", np.quantile(res, [0.5, 0.99]), res.max())
