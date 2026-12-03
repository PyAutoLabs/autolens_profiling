# RESEARCH PROTOTYPE (point_solver_robust, 2026-11-28 to 2026-12-03), not library code: kept because it is the
# code the evidence in results/cluster/image_plane/point_solver/ was produced with. The library version is
# al.CertifiedPointSolver (PyAutoLens#909). See scripts/cluster/image_plane/point_solver/README.md.
"""Bounds for the elliptical NFW (kernel: nfw_elliptical.py), behind the same interface as pie_elliptical.PieBounds
(JAX, stacked parameters) and bounds_elliptical.PieceBound (NumPy reference solver). 2026-12-02.

Unit profile: kappa_s = 1, r_s = 1, axis ratio q (frame). alpha(x) = kappa_s r_s alpha_u((x - c) / r_s; q), so
D alpha = kappa_s D alpha_u and D^2 alpha = (kappa_s / r_s) D^2 alpha_u; with t = r / r_s (r = distance from the centre):

  C2  M_up(d) = |kappa_s| m(q, d / r_s) / r_s,  m(q, t) >= sup_{|x| >= t, |u| = 1} |D^2 alpha_u(x)[u, u]|      TABLE
  C1  L_up(d) = |kappa_s| l(q, d / r_s),        l(q, t) >= sup_{|x| >= t} ||D alpha_u(x)||                      TABLE
  C0  A(T) <= |kappa_s| r_s min(a_up(q, d/r_s), a_dn(q, D/r_s)),  a_up >= sup_{|x| >= t} |alpha_u|,
      a_dn >= sup_{|x| <= t} |alpha_u|                                                                           TABLE
  ball  the Lipschitz constant of D alpha over a ball at distance >= d is M_up(d) (polarisation, as bounds.py)
  C2 and C1 are infinite for d < T_LO r_s (the convergence has a logarithmic cusp: D^2 alpha ~ 1/r, ||D alpha|| ~
  ln(1/r)); C0 alone is used there and it vanishes like D ln(1/D) at the centre (a_dn).

Tables: q nodes log-uniform Q_MIN .. 1 (N_Q), t nodes T_LO .. T_HI log-uniform with ratio T_RHO (node k covers
[t_k, t_{k+1}) for m, l, a_up; a_dn uses the node at or above D), N_PHI position angles per quadrant (the profile is
symmetric under x' -> -x' and y' -> -y'). Derivatives are EXACT autodiff (jax.hessian / jacfwd of the stable kernel),
except within FOCAL_FD r_s of a focus, where autodiff of N / (z^2 - e^2) loses digits (~eps / delta^3): there the
values are replaced by 4th-order central finite differences (step 1e-5 r_s) of the (round-off accurate) kernel
(FD vs autodiff Hessian: 7e-6 relative at 1e-3 r_s from a focus, 3.6e-5 at 1e-5, 1e-3 at 1e-6, where autodiff fails). Direction sup: pie_elliptical._dir_sup (36 directions + the proven Lipschitz margin).
Safety, all from the computed values: per (q, t) node exp(max adjacent log ratio over position angle); per q row
exp(2 max adjacent log ratio over t within +-2 intervals of the node) (between t nodes; local, because the far field falls like t^-3); per q interval max(two rows) exp(|log ratio|) elementwise; and
TABLE_SAFETY overall. a_dn below T_LO: |alpha_u| ~ t ln(1/t) is increasing along every ray there (checked by
test_nfw_elliptical.py tables from 1e-300 to T_LO), so a_dn(T_LO) covers [0, T_LO]. Beyond T_HI the last node is used
(m, l, a decrease there: checked on the last nodes when the table is built).

Noise per profile: NOISE_FACTOR eps |kappa_s| r_s a_up(q, 0) (kernel error, measured in test_nfw_elliptical.py) + the
input-rounding term (x - c and the rotation rounded: a displacement eta <= 8 eps (|x| + |c|)):
  d - eta >= T_LO r_s:  L_up(d - eta) eta;   otherwise  max(L_up(T_LO r_s) eta, 2 |kappa_s| r_s a_dn((T_LO r_s + 2 eta)/r_s)).
"""

from __future__ import annotations

import sys as _sys  # noqa: E402  (autolens_profiling: the harness folder holds _paths.py)

_sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import _paths  # noqa: E402,F401  (harness, prototype/ and _oracle on sys.path)

import math
import time
from pathlib import Path

import numpy as np

import jax
import jax.numpy as jnp

import nfw_elliptical as NE

jax.config.update("jax_enable_x64", True)

EPS = float(np.finfo(float).eps)
HERE = Path(__file__).resolve().parent
TABLE_FILE = __import__("_paths").RESULTS / "elliptical_nfw" / "nfw_tables.npz"

Q_MIN = 0.2
N_Q = 81
T_LO, T_HI, T_RHO = 1e-14, 1e6, 1.02
N_T = int(math.ceil(math.log(T_HI / T_LO) / math.log(T_RHO))) + 1
N_PHI = 721
TABLE_SAFETY = 1.01
NOISE_FACTOR = 512.0  # 2026-12-02, review 2 finding F1: was 64, measured op by op (worst 0.44 of it). Under jax.jit the
#                        kernel error reaches 1.20 x 64 eps CA (0.97 < xi < 0.995, 1 - q < 1e-3; it depends on how XLA
#                        compiles the call). 512 is 6.4 x the worst compiled error seen. MEASURED, not proved:
#                        scripts/test_nfw_kernel_compiled.py must be re-run on any new JAX version or compile path.
FOCAL_FD = 1e-3


def t_nodes():
    return T_LO * T_RHO ** np.arange(N_T)


def q_nodes():
    return np.exp(np.linspace(math.log(Q_MIN), 0.0, N_Q))


# ============================================================================ exact derivatives of the unit profile
def _unit_alpha(pt, q):
    ax, ay = NE.nfw_frame(pt[1], pt[0], q)  # pt = (y', x')
    return jnp.stack([ay, ax])  # (alpha_y', alpha_x')


_A = jax.jit(jax.vmap(_unit_alpha, in_axes=(0, None)))
_H = jax.jit(jax.vmap(jax.hessian(_unit_alpha), in_axes=(0, None)))
_J = jax.jit(jax.vmap(jax.jacfwd(_unit_alpha), in_axes=(0, None)))


def _fd_derivs(pts, q, h):
    """4th-order central differences of the kernel: J (n,2,2), H (n,2,2,2) at pts (n,2) (y', x')."""
    f = lambda P: np.asarray(_A(jnp.asarray(P), float(q)))
    n = len(pts)
    J = np.zeros((n, 2, 2))
    H = np.zeros((n, 2, 2, 2))
    E = np.eye(2)
    for i in range(2):
        ei = E[i] * h
        fp1, fm1, fp2, fm2 = f(pts + ei), f(pts - ei), f(pts + 2 * ei), f(pts - 2 * ei)
        J[:, :, i] = (8 * (fp1 - fm1) - (fp2 - fm2)) / (12 * h)
        H[:, :, i, i] = (-fp2 + 16 * fp1 - 30 * f(pts) + 16 * fm1 - fm2) / (12 * h * h)
    a = lambda s1, s2: f(pts + s1 * E[0] * h + s2 * E[1] * h)
    Hxy = (a(1, 1) - a(1, -1) - a(-1, 1) + a(-1, -1)) / (4 * h * h)
    H[:, :, 0, 1] = H[:, :, 1, 0] = Hxy
    return J, H


def point_values(pts, q):
    """Exact (autodiff; FD next to a focus) M = sup_u |D^2 alpha_u[u,u]|, L = ||D alpha_u||, A = |alpha_u| at pts."""
    import pie_elliptical as PE

    pts = np.asarray(pts, float)
    P = jnp.asarray(pts)
    H = np.array(_H(P, float(q)))
    J = np.array(_J(P, float(q)))
    al = np.array(_A(P, float(q)))
    e = math.sqrt((1 - q) * (1 + q))
    if e > 0:
        df = np.minimum(np.hypot(pts[:, 1] - e, pts[:, 0]), np.hypot(pts[:, 1] + e, pts[:, 0]))
        near = df < FOCAL_FD
        if near.any():
            Jf, Hf = _fd_derivs(pts[near], q, 1e-3 * FOCAL_FD * 10)
            J[near], H[near] = Jf, Hf
    M = PE._dir_sup(H)
    Js = 0.5 * (J + np.swapaxes(J, 1, 2))
    a_, h_ = (
        0.5 * (Js[:, 0, 0] + Js[:, 1, 1]),
        np.hypot(0.5 * (Js[:, 0, 0] - Js[:, 1, 1]), Js[:, 0, 1]),
    )
    L = np.abs(a_) + h_
    A = np.hypot(al[:, 0], al[:, 1])
    return M, L, A


def _row(q, t, n_phi=N_PHI, chunk=200_000):
    phis = np.linspace(0.0, 0.5 * np.pi, n_phi)
    tt, pp = np.meshgrid(t, phis, indexing="ij")
    pts = np.stack([(tt * np.sin(pp)).ravel(), (tt * np.cos(pp)).ravel()], 1)
    M = np.empty(len(pts))
    L = np.empty(len(pts))
    A = np.empty(len(pts))
    for i in range(0, len(pts), chunk):
        M[i : i + chunk], L[i : i + chunk], A[i : i + chunk] = point_values(pts[i : i + chunk], q)
    out = []
    for V in (M.reshape(tt.shape), L.reshape(tt.shape), A.reshape(tt.shape)):
        if not np.all(np.isfinite(V)):
            raise ValueError(f"non-finite table value at q {q}")
        pos = (V[:, 1:] > 0) & (V[:, :-1] > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            dl = np.abs(np.diff(np.log(np.where(V > 0, V, 1.0)), axis=1))
        lr_phi = np.where(pos, dl, 0.0).max(1)
        out.append((V.max(1) * np.exp(lr_phi), float(lr_phi.max())))
    return out


def build_tables(path=TABLE_FILE, force=False, log=print):
    """m_up, l_up, a_up, a_dn of shape (N_Q - 1, N_T) per q interval, all safety factors applied."""
    if path.exists() and not force:
        return dict(np.load(path))
    t0 = time.time()
    t = t_nodes()
    qs = q_nodes()
    rows = {k: [] for k in ("m", "l", "a_up", "a_dn")}
    info = []
    for k, q in enumerate(qs):
        (m_t, lrm), (l_t, lrl), (a_t, lra) = _row(q, t)
        tail_dec = bool(
            np.all(np.diff(m_t[-30:]) < 0)
            and np.all(np.diff(l_t[-30:]) < 0)
            and np.all(np.diff(a_t[-30:]) < 0)
        )
        lr_t = 0.0
        loc = {}
        for name, v in (("m", m_t), ("l", l_t), ("a", a_t)):
            lr = np.abs(np.diff(np.log(v)))  # (N_T - 1,) adjacent-node log ratios
            lr_t = max(lr_t, float(lr.max()))
            # between-node factor, LOCAL: node k covers [t_k, t_k+1); use the largest ratio within +-2 intervals
            pad = np.concatenate([[lr[0]] * 2, lr, [lr[-1]] * 3])
            loc[name] = np.exp(2 * np.max(np.stack([pad[j : j + N_T] for j in range(5)]), 0))
        rows["m"].append(np.maximum.accumulate((m_t * loc["m"])[::-1])[::-1])
        rows["l"].append(np.maximum.accumulate((l_t * loc["l"])[::-1])[::-1])
        rows["a_up"].append(np.maximum.accumulate((a_t * loc["a"])[::-1])[::-1])
        rows["a_dn"].append(np.maximum.accumulate(a_t * loc["a"]))
        info.append((q, lrm, lrl, lra, lr_t, tail_dec))
        if k % 10 == 0:
            log(
                f"  q {q:.4f}: phi log-ratio M {lrm:.4f} L {lrl:.4f} A {lra:.4f}, t log-ratio {lr_t:.4f}, tail "
                f"decreasing {tail_dec} ({time.time() - t0:.0f} s)"
            )
    tab = {}
    for name, R in rows.items():
        R = np.array(R)
        lr_q = np.abs(np.diff(np.log(R), axis=0))
        tab["nfwe_" + name] = np.maximum(R[:-1], R[1:]) * np.exp(lr_q) * TABLE_SAFETY
        tab["nfwe_" + name + "_node"] = R
    info = np.array(info, float)
    tab.update(
        nfwe_q=qs,
        nfwe_t=t,
        nfwe_info=info,
        nfwe_build_s=np.array(time.time() - t0),
        nfwe_tail_decreasing=np.array(bool(info[:, 5].all())),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **tab)
    return tab


# ============================================================================ JAX bounds (stacked parameters)
class NfweBounds:
    """Bounds for stacked elliptical NFWs p = {"c" (n,2), "q", "phi", "ks", "rs" (n,)}; same method names and shapes as
    pie_elliptical.PieBounds (M_up, L_up, eps, noise, noise_input, CA) plus A_bound and A_max."""

    def __init__(self, tab: dict | None = None):
        tab = build_tables() if tab is None else tab
        self.m_np = np.asarray(tab["nfwe_m"])
        self.l_np = np.asarray(tab["nfwe_l"])
        self.aup_np = np.asarray(tab["nfwe_a_up"])
        self.adn_np = np.asarray(tab["nfwe_a_dn"])
        self.lnq0 = float(np.log(tab["nfwe_q"][0]))
        self.dlnq = float(np.log(tab["nfwe_q"][1]) - np.log(tab["nfwe_q"][0]))
        self.nq = len(tab["nfwe_q"])
        self.log_rho = math.log(T_RHO)

    # --- indices
    def _iq(self, q):
        i = jnp.floor((jnp.log(jnp.maximum(q, 1e-300)) - self.lnq0) / self.dlnq)
        return jnp.clip(i, 0, self.nq - 2).astype(jnp.int32)

    def _it_floor(self, t):
        k = jnp.floor(jnp.log(jnp.maximum(t, 1e-300) / T_LO) / self.log_rho)
        return jnp.clip(k, 0, N_T - 1).astype(jnp.int32)

    def _it_ceil(self, t):
        k = jnp.ceil(jnp.log(jnp.maximum(t, 1e-300) / T_LO) / self.log_rho)
        return jnp.clip(k, 0, N_T - 1).astype(jnp.int32)

    def _bad(self, q):
        return (q < Q_MIN * (1 - 1e-12)) | (q > 1.0)

    def _look(self, arr, p, idx):
        return jnp.asarray(arr)[self._iq(p["q"])[:, None], idx]

    # --- envelopes, (n, N) for distances d (n, N)
    def M_up(self, p, d):
        rs, ks = p["rs"][:, None], jnp.abs(p["ks"])[:, None]
        t = d / rs
        v = self._look(self.m_np, p, self._it_floor(t)) * ks / rs
        return jnp.where(self._bad(p["q"])[:, None] | (t < T_LO), jnp.inf, v)

    def L_up(self, p, d):
        rs, ks = p["rs"][:, None], jnp.abs(p["ks"])[:, None]
        t = d / rs
        v = self._look(self.l_np, p, self._it_floor(t)) * ks
        return jnp.where(self._bad(p["q"])[:, None] | (t < T_LO), jnp.inf, v)

    def A_bound(self, p, d, D):
        """sup |alpha| over the annulus d <= r <= D (n, N)."""
        rs, ks = p["rs"][:, None], jnp.abs(p["ks"])[:, None]
        up = self._look(self.aup_np, p, self._it_floor(d / rs))
        tD = D / rs
        dn = jnp.where(tD >= T_HI, jnp.inf, self._look(self.adn_np, p, self._it_ceil(tD)))
        v = jnp.minimum(up, dn) * ks * rs
        return jnp.where(self._bad(p["q"])[:, None], jnp.inf, v)

    def CA(self, p):
        """(n,) global sup |alpha| (also the amplitude of the kernel noise)."""
        v = jnp.asarray(self.aup_np)[self._iq(p["q"]), 0] * jnp.abs(p["ks"]) * p["rs"]
        return jnp.where(self._bad(p["q"]), jnp.inf, v)

    A_max = CA

    def eps(self, p, d, D, R, s):
        """min(C2, C1, C0) per profile and triangle: d, D (n, N) distance range, R circumradius, s side."""
        M = self.M_up(p, d)
        L = self.L_up(p, d)
        A = self.A_bound(p, d, D)
        return jnp.minimum(jnp.minimum(M * (R * R / 2), L * s), 2 * A)

    def noise(self, p):
        """(n,) |alpha_kernel - alpha_exact| at any point, for an exactly represented offset x - c."""
        return NOISE_FACTOR * EPS * self.CA(p)

    def noise_input(self, p, d, xabs):
        """(n, N) input-rounding term for points at distance >= d (xabs >= |x| + |c|): module docstring.
        2026-12-02 (phase 8 fix): the table rows are read directly (node 0 for the cusp branch); the first version called
        L_up(T_LO r_s), which rounds to t < T_LO for some r_s and returned inf, so every cell holding an NFW centre carried
        infinite noise (sound, but such a cell could never be excluded)."""
        rs, ks = p["rs"][:, None], jnp.abs(p["ks"])[:, None]
        eta = 8.0 * EPS * xabs
        tf = (d - eta) / rs
        far = tf >= T_LO
        l_far = self._look(self.l_np, p, self._it_floor(jnp.maximum(tf, T_LO))) * ks
        l_lo = self._look(self.l_np, p, jnp.zeros_like(self._it_floor(tf))) * ks
        a_lo = self._look(self.adn_np, p, self._it_ceil(T_LO + 2 * eta / rs)) * ks * rs
        v = jnp.where(far, l_far * eta, jnp.maximum(l_lo * eta, 2 * a_lo))
        return jnp.where(self._bad(p["q"])[:, None], jnp.inf, v)


# ============================================================================ NumPy reference solver (solver_certified)
NFWE_CLASSES = (
    "NFW",
    "NFWStable",
    "NFWMCRLudlow",
    "NFWMCRScatterLudlow",
)  # elliptical; NFWSph etc. keep the spherical family
_NP_TAB: dict = {}


def _np_tables():
    if not _NP_TAB:
        t = build_tables()
        _NP_TAB.update({k: np.asarray(v) for k, v in t.items()})
    return _NP_TAB


def _np_look(name, q, t, ceil=False):
    T = _np_tables()
    lnq0 = math.log(T["nfwe_q"][0])
    dl = math.log(T["nfwe_q"][1]) - lnq0
    iq = int(np.clip(math.floor((math.log(max(q, 1e-300)) - lnq0) / dl), 0, len(T["nfwe_q"]) - 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.log(np.maximum(np.asarray(t, float), 1e-300) / T_LO) / math.log(T_RHO)
    k = np.clip(np.ceil(x) if ceil else np.floor(x), 0, N_T - 1).astype(np.int64)
    return T["nfwe_" + name][iq][k]


def _import_B():
    import bounds as B

    return B


class NfweProfile:
    """One elliptical NFW as a profile-like object (deflections_yx_2d_from(grid=...)) through the stable kernel."""

    def __init__(self, pc):
        self.pc = pc
        self.centre = tuple(pc["c"])

    def deflections_yx_2d_from(self, grid, xp=np, **kwargs):
        X = np.asarray(grid.array if hasattr(grid, "array") else grid, float).reshape(-1, 2)
        pc = self.pc
        out = NE.nfw_defl(
            np.array([pc["c"]], float),
            np.array([pc["q"]]),
            np.array([pc["phi"]]),
            np.array([pc["ks"]]),
            np.array([pc["rs"]]),
            X,
            xp=np,
        )
        return out[0]


def make_piece_bound(pc):
    """bounds.py-style ProfileBound (kind "nfwe") for one elliptical NFW pc = params_of(profile)."""
    B = _import_B()

    class NfwePieceBound(B.ProfileBound):
        def M_env(self, d, pointwise=False):
            d = np.asarray(d, float)
            C = self.C
            v = abs(C["ks"]) * _np_look("m", C["q"], d / C["rs"]) / C["rs"]
            return np.where((d / C["rs"] < T_LO) | (C["q"] < Q_MIN * (1 - 1e-12)), np.inf, v)

        def L_env(self, d):
            d = np.asarray(d, float)
            C = self.C
            v = abs(C["ks"]) * _np_look("l", C["q"], d / C["rs"])
            return np.where((d / C["rs"] < T_LO) | (C["q"] < Q_MIN * (1 - 1e-12)), np.inf, v)

        def A_env(self, d, D):
            C = self.C
            d = np.asarray(d, float)
            D = np.asarray(D, float)
            up = _np_look("a_up", C["q"], d / C["rs"])
            dn = np.where(
                D / C["rs"] >= T_HI, np.inf, _np_look("a_dn", C["q"], D / C["rs"], ceil=True)
            )
            return abs(C["ks"]) * C["rs"] * np.minimum(up, dn)

        @property
        def A_max(self):
            C = self.C
            return abs(C["ks"]) * C["rs"] * float(_np_look("a_up", C["q"], np.array([0.0]))[0])

        def eps(self, d, D, R, lmax, mode="full"):
            c2 = self.M_env(d) * (R * R / 2)
            if mode == "c2":
                return c2
            c0 = 2 * self.A_env(d, D)
            if mode == "c2c0":
                return np.minimum(c2, c0)
            return np.minimum(np.minimum(c2, self.L_env(d) * lmax), c0)

        def noise(self, r, repaired=False):
            # kernel noise + input rounding of x - c, |x| <= |c| + r + 200 (fields within +-62" here, as PieceBound)
            r = np.asarray(r, float)
            C = self.C
            cabs = float(np.hypot(*np.asarray(self.centre, float).reshape(-1)[:2]))
            eta = 8 * EPS * (2 * cabs + r + 200.0)
            tf = (r - eta) / C["rs"]
            far = tf >= T_LO
            with np.errstate(
                over="ignore", invalid="ignore"
            ):  # phase 8 fix: table rows read directly
                l_far = abs(C["ks"]) * _np_look("l", C["q"], np.maximum(tf, T_LO))
                l_lo = abs(C["ks"]) * _np_look("l", C["q"], np.full_like(r, T_LO))
                a_lo = (
                    abs(C["ks"])
                    * C["rs"]
                    * _np_look("a_dn", C["q"], T_LO + 2 * eta / C["rs"], ceil=True)
                )
                inp = np.where(far, l_far * eta, np.maximum(l_lo * eta, 2 * a_lo))
                inp = np.where(C["q"] < Q_MIN * (1 - 1e-12), np.inf, inp)
            return NOISE_FACTOR * EPS * self.A_max + inp

        def alpha_model(self, pts):
            return NfweProfile(self.pc).deflections_yx_2d_from(np.asarray(pts, float))

    pb = NfwePieceBound(
        "NFW",
        "nfwe",
        "enveloped (2-D table in q and r/r_s)",
        np.asarray(pc["c"], float),
        "nfwe",
        C=dict(pc),
        note="elliptical NFW",
    )
    pb.pc = pc
    return pb


def bounds_of_profile(p):
    """[(ProfileBound, profile-like object)]: elliptical NFW -> one nfwe bound + its stable-kernel profile; elliptical
    dPIE -> bounds_elliptical pieces; anything else -> bounds.bound_for_profile."""
    import bounds_elliptical as BE

    B = _import_B()
    if type(p).__name__ in NFWE_CLASSES:
        try:
            pc = NE.params_of(p)
        except ValueError as exc:
            return [
                (
                    B.ProfileBound(
                        "NFW", "nfwe", "none", np.asarray(p.centre, float), "none", note=str(exc)
                    ),
                    p,
                )
            ]
        if pc["q"] < Q_MIN or not (pc["ks"] > 0 and pc["rs"] > 0):
            return [
                (
                    B.ProfileBound(
                        "NFW",
                        "nfwe",
                        "none",
                        np.asarray(p.centre, float),
                        "none",
                        note=f"outside the supported range: {pc}",
                    ),
                    p,
                )
            ]
        return [(make_piece_bound(pc), NfweProfile(pc))]
    return BE.bounds_of_profile(p)


def lens_bounds_x(lensmap):
    """bounds_elliptical.lens_bounds_e with elliptical NFWs as well (the drop-in for solve_certified(..., lb=...))."""
    B = _import_B()
    profs = B.mass_profiles(lensmap)
    zs = sorted({z for _, z in profs})
    flags = {"multi_plane": len(zs) > 1, "no_bound": False, "ratio_inconsistent": False}
    bounds, objs = [], []
    for p, _ in profs:
        for pb, ob in bounds_of_profile(p):
            bounds.append(pb)
            objs.append(ob)
    missing = [(b.cls, b.note) for b in bounds if b.status == "none"]
    flags["no_bound"] = bool(missing)
    ratio, ok, _ = B.distance_ratio(lensmap, profs) if profs else (1.0, True, None)
    flags["ratio_inconsistent"] = not ok
    return {
        "bounds": bounds,
        "profiles": objs,
        "ratio": ratio,
        "flags": flags,
        "lens_redshifts": zs,
        "missing": missing,
        "families": sorted({(b.cls, b.status) for b in bounds}),
    }


def stable_tracer_x(tracer):
    """Deep copy of the tracer with every elliptical dPIE replaced by bounds_elliptical.dPIEMassB0Stable and every
    elliptical NFW (class in NFWE_CLASSES, or subclass with ell_comps != 0) by NFWStable (same parameters)."""
    import bounds_elliptical as BE

    t2 = BE.stable_tracer(tracer)
    for g in t2.galaxies:
        for name, val in list(vars(g).items()):
            if type(val).__name__ in NFWE_CLASSES:
                setattr(g, name, nfw_stable_from(val))
    return t2


def nfw_stable_from(p):
    """A library-compatible NFW (same centre, ell_comps, kappa_s, scale_radius) evaluated by the stable kernel."""
    import autogalaxy as ag

    class NFWStable(ag.mp.NFW):
        def deflections_yx_2d_from(self, grid, xp=np, **kwargs):
            X = np.asarray(grid.array if hasattr(grid, "array") else grid, float).reshape(-1, 2)
            return NE.nfw_defl_profile(self, X, xp=np)

    return NFWStable(
        centre=tuple(float(v) for v in p.centre),
        ell_comps=tuple(float(v) for v in p.ell_comps),
        kappa_s=float(p.kappa_s),
        scale_radius=float(p.scale_radius),
    )
