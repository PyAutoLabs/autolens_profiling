"""review2: adversarial local search for table violations: maximise true/table for M, L, a_up, a_dn over (q, t, phi)
with the table cell (iq, k) held fixed (so the search climbs within the region one table entry must cover).
Values by autodiff of the kernel (points within 1e-3 r_s of a focus are skipped; checked separately in r2_focus_M)."""

import sys, math
import numpy as np

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).resolve().parents[1])
)  # harness (autolens_profiling)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import _paths  # noqa: E402,F401  (prototype/ on sys.path)
import jax, jax.numpy as jnp
import nfw_elliptical_bounds as NB, pie_elliptical as PE

T = dict(np.load(NB.TABLE_FILE))
qn = T["nfwe_q"]
lq = np.log(qn)
tn = NB.t_nodes()
rng = np.random.default_rng(int(sys.argv[1]))
H_ = jax.jit(jax.vmap(jax.hessian(NB._unit_alpha), in_axes=(0, 0)))
J_ = jax.jit(jax.vmap(jax.jacfwd(NB._unit_alpha), in_axes=(0, 0)))
A_ = jax.jit(jax.vmap(NB._unit_alpha, in_axes=(0, 0)))


def vals(q, t, ph):
    P = jnp.asarray(np.stack([t * np.sin(ph), t * np.cos(ph)], 1))
    Q = jnp.asarray(q)
    H = np.asarray(H_(P, Q))
    J = np.asarray(J_(P, Q))
    a = np.asarray(A_(P, Q))
    M = PE._dir_sup(H)
    Js = 0.5 * (J + np.swapaxes(J, 1, 2))
    L = np.abs(0.5 * (Js[:, 0, 0] + Js[:, 1, 1])) + np.hypot(
        0.5 * (Js[:, 0, 0] - Js[:, 1, 1]), Js[:, 0, 1]
    )
    e = np.sqrt(np.maximum((1 - q) * (1 + q), 0))
    nf = (
        np.minimum(
            np.hypot(t * np.cos(ph) - e, t * np.sin(ph)),
            np.hypot(t * np.cos(ph) + e, t * np.sin(ph)),
        )
        < 1e-3
    )
    return M, L, np.hypot(a[:, 0], a[:, 1]), nf


def ratio(which, iq, k, q, t, ph):
    M, L, A, nf = vals(q, t, ph)
    tab = {
        "M": T["nfwe_m"][iq, k],
        "L": T["nfwe_l"][iq, k],
        "Aup": T["nfwe_a_up"][iq, k],
        "Adn": T["nfwe_a_dn"][iq, np.minimum(k + 1, NB.N_T - 1)],
    }[which]
    v = {"M": M, "L": L, "Aup": A, "Adn": A}[which] / tab
    return np.where(nf, 0, v)


N = 4000
for which in ("M", "L", "Aup", "Adn"):
    iq = rng.integers(0, len(qn) - 1, N)
    k = rng.integers(0, NB.N_T - 2, N)
    # interesting regions more often: near xi ~ e, 1, small t, edges in q
    k[: N // 4] = rng.integers(0, 60, N // 4)
    iq[N // 4 : N // 2] = rng.choice([0, 1, len(qn) - 3, len(qn) - 2], N // 4)
    uq, ut, up = rng.uniform(size=N), rng.uniform(size=N), rng.uniform(0, 2 * np.pi, N)
    f = lambda uq, ut, up: ratio(
        which,
        iq,
        k,
        np.exp(lq[iq] + uq * (lq[iq + 1] - lq[iq])),
        tn[k] * (tn[k + 1] / tn[k]) ** ut,
        up,
    )
    r = f(uq, ut, up)
    sig = 0.2
    for it in range(40):
        uq2 = np.clip(uq + sig * rng.normal(size=N), 0, 1 - 1e-12)
        ut2 = np.clip(ut + sig * rng.normal(size=N), 0, 1 - 1e-12)
        up2 = up + sig * rng.normal(size=N)
        r2 = f(uq2, ut2, up2)
        b = r2 > r
        uq, ut, up, r = (
            np.where(b, uq2, uq),
            np.where(b, ut2, ut),
            np.where(b, up2, up),
            np.where(b, r2, r),
        )
        sig *= 0.93
    j = int(np.argmax(r))
    q = math.exp(lq[iq[j]] + uq[j] * (lq[iq[j] + 1] - lq[iq[j]]))
    t = tn[k[j]] * (tn[k[j] + 1] / tn[k[j]]) ** ut[j]
    print(
        f"{which}: max true/table {r[j]:.5f} at q {q!r} t {t!r} phi {up[j] % (2 * np.pi)!r} (iq {iq[j]}, k {k[j]}); "
        f"quantile .99 {np.quantile(r, 0.99):.4f}",
        flush=True,
    )
