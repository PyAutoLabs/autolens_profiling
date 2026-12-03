"""review2: kernel error |alpha_kernel - alpha_exact| / (NOISE_FACTOR eps CA(q)) (the solver's per-profile kernel-noise
allowance), adversarial regions. Kernel evaluated with xp = jnp (what the solver runs). Reference: r2_ref.closed_alpha
at 60 digits (validated against my Keeton integrals in r2_check_ref.py)."""

import sys, math, time
import numpy as np

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).resolve().parents[1])
)  # harness (autolens_profiling)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import _paths  # noqa: E402,F401  (prototype/ on sys.path)
import jax, jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
import nfw_elliptical as NE
import nfw_elliptical_bounds as NB
import r2_ref as R

rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
n = int(sys.argv[2]) if len(sys.argv) > 2 else 300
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


regions = {}


def add(name, q, x, y):
    regions.setdefault(name, []).append((q, x, y))


for _ in range(n):
    q = rng.choice([0.2, 0.2 + 1e-3, rng.uniform(0.2, 1), 1 - 10 ** rng.uniform(-14, -1)])
    e = math.sqrt((1 - q) * (1 + q))
    d = 10 ** rng.uniform(-12, -1)
    p = rng.uniform(0, 2 * np.pi)
    add("focus", q, e * rng.choice([-1, 1]) + d * math.cos(p), d * math.sin(p))
    for xit, nm in (
        (0.995, "switch"),
        (1.0, "xi1"),
        (math.sqrt(1 - 0.1), "fser_lo"),
        (math.sqrt(1.1), "fser_hi"),
    ):
        xi = xit * (1 + rng.normal(0, 3e-3))
        p = rng.uniform(0, 2 * np.pi)
        add(nm, q, xi * math.cos(p), q * xi * math.sin(p))
    t = 10 ** rng.uniform(-300, -14)
    p = rng.uniform(0, 2 * np.pi)
    add("tiny", q, t * math.cos(p), t * math.sin(p))
    t = 10 ** rng.uniform(-14, 0)
    p = rng.uniform(0, 2 * np.pi)
    add("small", q, t * math.cos(p), t * math.sin(p))
    t = 10 ** rng.uniform(1, 8)
    p = rng.uniform(0, 2 * np.pi)
    add("far", q, t * math.cos(p), t * math.sin(p))
    # near the axes (f3 small, x2 -> 0, lambda small)
    t = 10 ** rng.uniform(-3, 1)
    add("axis", q, t * rng.choice([-1, 1]), t * 10 ** rng.uniform(-16, -4) * rng.choice([-1, 1]))
    add("axis_y", q, t * 10 ** rng.uniform(-16, -4), t * rng.choice([-1, 1]))

t0 = time.time()
for name, L in regions.items():
    A = np.array(L)
    kx, ky = (
        np.asarray(v)
        for v in kern(jnp.asarray(A[:, 1]), jnp.asarray(A[:, 2]), jnp.asarray(A[:, 0]))
    )
    worst = (0, None)
    for i, (q, x, y) in enumerate(L):
        ax, ay = R.closed_alpha(x, y, q, dps=60)
        err = math.hypot(kx[i] - float(ax), ky[i] - float(ay))
        r = err / (NB.NOISE_FACTOR * NB.EPS * CA(q))
        if not np.isfinite(r):
            r = np.inf
        if r > worst[0]:
            worst = (r, (q, x, y, float(kx[i]), float(ax), float(ky[i]), float(ay)))
    print(f"{name:8s} n {len(L)} worst err/allowance {worst[0]:.3g} at {worst[1]}", flush=True)
print(f"{time.time() - t0:.0f} s")
