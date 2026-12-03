"""review2: pointwise check of the nfwe tables. For random (q, x) compute M(x), L(x), |alpha(x)| (the module's own
point_values: autodiff, FD near a focus) and compare with the table entry the solver would use for a cell whose
distance range contains |x|:  m[iq, floor(t)], l[iq, floor(t)], a_up[iq, floor(t)], a_dn[iq, ceil(t)].
Ratios > 1 are violations. Sampling: q uniform / near nodes' midpoints / edges; t log-uniform, near foci, near xi = 1,
near the S_SW switch xi = 0.995; position angle uniform. Prints the worst ratios."""

import sys, math, time
import numpy as np

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).resolve().parents[1])
)  # harness (autolens_profiling)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import _paths  # noqa: E402,F401  (prototype/ on sys.path)
import nfw_elliptical_bounds as NB

rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
NPER = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
T = dict(np.load(NB.TABLE_FILE))
qn = T["nfwe_q"]
lnq0 = math.log(qn[0])
dl = math.log(qn[1]) - lnq0


def idx(t, ceil=False):
    x = np.log(np.maximum(t, 1e-300) / NB.T_LO) / math.log(NB.T_RHO)
    return np.clip(np.ceil(x) if ceil else np.floor(x), 0, NB.N_T - 1).astype(int)


def iq(q):
    return int(np.clip(math.floor((math.log(q) - lnq0) / dl), 0, len(qn) - 2))


def qsamples(n):
    a = rng.uniform(0.2, 1.0, n // 3)
    k = rng.integers(0, len(qn) - 1, n // 3)
    b = np.exp(np.log(qn[k]) + rng.uniform(0, 1, n // 3) * dl)  # anywhere inside an interval
    c = np.concatenate([[0.2, 1.0, 0.2 * (1 + 1e-9), 1 - 1e-9, 1 - 1e-6, 1 - 1e-4, 0.999, 0.99]])
    return np.concatenate([a, b, c, 1 - 10 ** rng.uniform(-12, -1, n - len(a) - len(b) - len(c))])


def pv(pts, q):
    import pie_elliptical as PE, jax.numpy as jnp

    H = np.array(NB._H(jnp.asarray(pts), float(q)))
    J = np.array(NB._J(jnp.asarray(pts), float(q)))
    al = np.array(NB._A(jnp.asarray(pts), float(q)))
    e = math.sqrt(max((1 - q) * (1 + q), 0))
    if e > 0:
        df = np.minimum(np.hypot(pts[:, 1] - e, pts[:, 0]), np.hypot(pts[:, 1] + e, pts[:, 0]))
        near = (df < NB.FOCAL_FD) & (np.hypot(pts[:, 0], pts[:, 1]) > 1e-3)
        if near.any():
            Jf, Hf = NB._fd_derivs(pts[near], q, 1e-5)
            J[near], H[near] = Jf, Hf
    M = PE._dir_sup(H)
    Js = 0.5 * (J + np.swapaxes(J, 1, 2))
    a_, h_ = (
        0.5 * (Js[:, 0, 0] + Js[:, 1, 1]),
        np.hypot(0.5 * (Js[:, 0, 0] - Js[:, 1, 1]), Js[:, 0, 1]),
    )
    return M, np.abs(a_) + h_, np.hypot(al[:, 0], al[:, 1])


worst = {k: (0.0, None) for k in ("M", "L", "Aup", "Adn")}
t0 = time.time()
qs = qsamples(int(sys.argv[3]) if len(sys.argv) > 3 else 60)
for q in qs:
    e = math.sqrt(max((1 - q) * (1 + q), 0.0))
    n = NPER
    # generic points
    t = 10 ** rng.uniform(-14, 6, n)
    ph = rng.uniform(0, 2 * np.pi, n)
    P = [np.stack([t * np.sin(ph), t * np.cos(ph)], 1)]  # (y', x')
    # near the foci
    if e > 0:
        dd = 10 ** rng.uniform(-9, -0.5, n)
        pp = rng.uniform(0, 2 * np.pi, n)
        P.append(np.stack([dd * np.sin(pp), e * rng.choice([-1, 1], n) + dd * np.cos(pp)], 1))
    # near xi = 1 and xi = 0.995 and xi = 2 (Jacobian switch) and xi=sqrt(1.3), sqrt(0.7)
    for xit in (1.0, 0.995, math.sqrt(1 - 0.1**2), 2.0, math.sqrt(1.1), math.sqrt(0.9)):
        ph = rng.uniform(0, 2 * np.pi, n // 4)
        xi = xit * (1 + rng.normal(0, 1e-3, n // 4))
        # xi^2 = x^2 + y^2/q^2 -> x = xi cos, y = q xi sin
        P.append(np.stack([q * xi * np.sin(ph), xi * np.cos(ph)], 1))
    P = np.concatenate(P)
    M, L, A = pv(P, q)
    t = np.hypot(P[:, 0], P[:, 1])
    i = iq(q)
    kf, kc = idx(t), idx(t, True)
    ok = t >= NB.T_LO
    rM = np.where(ok, M / T["nfwe_m"][i][kf], 0)
    rL = np.where(ok, L / T["nfwe_l"][i][kf], 0)
    rAu = A / T["nfwe_a_up"][i][kf]
    rAd = A / T["nfwe_a_dn"][i][kc]
    for name, r in (("M", rM), ("L", rL), ("Aup", rAu), ("Adn", rAd)):
        r = np.where(np.isfinite(r), r, np.inf)
        j = int(np.argmax(r))
        if r[j] > worst[name][0]:
            worst[name] = (float(r[j]), (float(q), float(P[j, 1]), float(P[j, 0]), float(t[j])))
print(f"{len(qs)} q values, {time.time() - t0:.0f} s")
for k, v in worst.items():
    print(k, "worst ratio %.6f" % v[0], "at (q, x', y', t) =", v[1])
