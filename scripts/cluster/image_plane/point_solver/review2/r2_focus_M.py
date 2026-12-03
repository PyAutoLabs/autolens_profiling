"""review2: independent check of M (direction-sup of D^2 alpha) next to the foci: my mpmath Hessian (r2_ref.hess_fd)
vs the module's point_values (FD there) and vs the table entry m[iq, floor(t)]."""

import sys, math
import numpy as np

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).resolve().parents[1])
)  # harness (autolens_profiling)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import _paths  # noqa: E402,F401  (prototype/ on sys.path)
import nfw_elliptical_bounds as NB, pie_elliptical as PE, r2_ref as R

T = dict(np.load(NB.TABLE_FILE))
qn = T["nfwe_q"]
lnq0 = math.log(qn[0])
dl = math.log(qn[1]) - lnq0
rng = np.random.default_rng(3)
for q in (0.2, 0.2 + 0.5 * (qn[1] - qn[0]), 0.5, 0.9, 0.99, 0.9999):
    e = math.sqrt(1 - q * q)
    iq = int(np.clip(math.floor((math.log(q) - lnq0) / dl), 0, len(qn) - 2))
    worst = 0
    for d in (1e-7, 1e-5, 1e-4, 1e-3, 1e-2):
        p = rng.uniform(0, 2 * np.pi)
        x, y = e + d * math.cos(p), d * math.sin(p)
        H = R.hess_fd(x, y, q, dps=70)
        Hn = np.array([[[float(H[i][j][k]) for k in range(2)] for j in range(2)] for i in range(2)])
        Hyx = Hn[::-1][:, ::-1][:, :, ::-1]  # (y', x') ordering as point_values
        Mmp = PE._dir_sup(Hyx[None])[0]
        Mpv = NB.point_values(np.array([[y, x]]), q)[0][0]
        t = math.hypot(x, y)
        k = int(np.clip(math.floor(math.log(t / NB.T_LO) / math.log(NB.T_RHO)), 0, NB.N_T - 1))
        tab = T["nfwe_m"][iq][k]
        print(
            f"q {q:.6f} d {d:.0e}: M_mp {Mmp:.10g} M_pointvalues {Mpv:.10g} (rel {abs(Mpv - Mmp) / Mmp:.1e}) table {tab:.6g} ratio {Mmp / tab:.4f}",
            flush=True,
        )
