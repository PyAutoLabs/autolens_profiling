"""review2: maximise kernel error / allowance near the switch (random restarts of a local search in (log(1-q), xi, phi))."""

import sys, math
import numpy as np

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).resolve().parents[1])
)  # harness (autolens_profiling)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import _paths  # noqa: E402,F401  (prototype/ on sys.path)
import nfw_elliptical as NE, nfw_elliptical_bounds as NB, r2_ref as R

T = dict(np.load(NB.TABLE_FILE))
qn = T["nfwe_q"]
lnq0 = math.log(qn[0])
dl = math.log(qn[1]) - lnq0
CA = lambda q: T["nfwe_a_up"][
    int(np.clip(math.floor((math.log(q) - lnq0) / dl), 0, len(qn) - 2)), 0
]
rng = np.random.default_rng(int(sys.argv[1]))


def ratio(z):
    lq, xi, p = z
    q = 1 - 10**lq
    if not (0.2 <= q <= 1):
        return 0
    x, y = xi * math.cos(p), q * xi * math.sin(p)
    kx, ky = NE.nfw_frame(np.float64(x), np.float64(y), np.float64(q), xp=np)
    ax, ay = R.closed_alpha(x, y, q, dps=45)
    return math.hypot(float(kx) - float(ax), float(ky) - float(ay)) / (
        NB.NOISE_FACTOR * NB.EPS * CA(q)
    )


best = (0, None)
for it in range(int(sys.argv[2])):
    z = np.array([rng.uniform(-8, -2), rng.uniform(0.97, 0.99499), rng.uniform(0, 2 * np.pi)])
    r = ratio(z)
    step = np.array([0.3, 0.002, 0.05])
    for k in range(60):
        z2 = z + step * rng.normal(size=3)
        z2[1] = min(z2[1], 0.994987)
        r2 = ratio(z2)
        if r2 > r:
            z, r = z2, r2
    if r > best[0]:
        best = (r, z.copy())
        lq, xi, p = z
        q = 1 - 10**lq
        print(
            f"ratio {r:.3f} q {q!r} x {xi * math.cos(p)!r} y {q * xi * math.sin(p)!r}", flush=True
        )
