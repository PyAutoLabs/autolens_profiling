"""review2: independent check of M, L, |alpha| at small t (1e-13 .. 1e-3 r_s) vs the tables (my mpmath derivatives)."""

import sys, math
import numpy as np

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).resolve().parents[1])
)  # harness (autolens_profiling)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import _paths  # noqa: E402,F401  (prototype/ on sys.path)
import mpmath as mp
import nfw_elliptical_bounds as NB, pie_elliptical as PE, r2_ref as R

T = dict(np.load(NB.TABLE_FILE))
qn = T["nfwe_q"]
lnq0 = math.log(qn[0])
dl = math.log(qn[1]) - lnq0
rng = np.random.default_rng(4)
worst = {"M": 0, "L": 0, "A": 0}
for q in (0.2, 0.2005, 0.35, 0.7, 0.97, 0.9999999):
    iq = int(np.clip(math.floor((math.log(q) - lnq0) / dl), 0, len(qn) - 2))
    for t in (1.0001e-14, 1e-13, 1e-11, 1e-8, 1e-5, 1e-3):
        for phi in (0.0, 0.03, 0.2, math.pi / 2 - 0.01, rng.uniform(0, math.pi / 2)):
            x, y = t * math.cos(phi), t * math.sin(phi)
            with mp.workdps(90):
                H = R.hess_fd(x, y, q, dps=90, h=mp.mpf(t) * mp.mpf("1e-12"))
                J = R.jac_fd(x, y, q, dps=90, h=mp.mpf(t) * mp.mpf("1e-20"))
                a = R.closed_alpha(x, y, q, dps=90)
            Hn = np.array(
                [[[float(H[i][j][k]) for k in range(2)] for j in range(2)] for i in range(2)]
            )
            M = PE._dir_sup(Hn[None])[0]
            Jn = np.array([[float(J[i][j]) for j in range(2)] for i in range(2)])
            Js = 0.5 * (Jn + Jn.T)
            L = np.max(np.abs(np.linalg.eigvalsh(Js)))
            A = math.hypot(float(a[0]), float(a[1]))
            k = int(np.clip(math.floor(math.log(t / NB.T_LO) / math.log(NB.T_RHO)), 0, NB.N_T - 1))
            kc = int(np.clip(math.ceil(math.log(t / NB.T_LO) / math.log(NB.T_RHO)), 0, NB.N_T - 1))
            r = (M / T["nfwe_m"][iq][k], L / T["nfwe_l"][iq][k], A / T["nfwe_a_dn"][iq][kc])
            for nm, v in zip(("M", "L", "A"), r):
                worst[nm] = max(worst[nm], v)
        print(f"q {q} t {t:.0e}: last ratios M {r[0]:.4f} L {r[1]:.4f} Adn {r[2]:.4f}", flush=True)
print("worst", worst)
