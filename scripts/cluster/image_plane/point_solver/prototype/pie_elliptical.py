# RESEARCH PROTOTYPE (point_solver_robust, 2026-11-28 to 2026-12-03), not library code: kept because it is the
# code the evidence in results/cluster/image_plane/point_solver/ was produced with. The library version is
# al.CertifiedPointSolver (PyAutoLens#909). See scripts/cluster/image_plane/point_solver/README.md.
"""Elliptical dPIE (al.mp.dPIEMass, al.mp.dPIEMassB0) for the certified solvers (2026-11-30).

Decomposition (checked against the library to round-off in test_elliptical.py)
------------------------------------------------------------------------------
The library's elliptical dPIE (Kassiola & Kovner 1993 / Lenstool ``ci05f``) with core ra, cut rs, strength b0 and
ellipticity eps = |ell_comps| (clipped to [1e-5, 0.99999] exactly as the library's ``_ellip``), axis ratio
q = (1 - eps) / (1 + eps), is

    alpha_dPIE = K [PIE(ra) - PIE(rs)],   K = b0 rs / (rs - ra),

with PIE(c) the unit (b0 = 1) cored isothermal ellipsoid of core c. In the profile frame (x' along the major axis)
PIE(c) is written here in the cancellation-free arctan / arctanh form (Keeton 2001's softened isothermal ellipsoid,
with core s = c (1 + eps) = 2 c / (1 + q)):

    psi = sqrt(q^2 (s^2 + x'^2) + y'^2),  e = sqrt(1 - q^2),  A = 2 q / ((1 + q) e),
    alpha_x' = A arctan(e x' / (psi + s)),  alpha_y' = A arctanh(e y' / (psi + q^2 s)).

PIE(0) is the library's ``Isothermal`` with einstein_radius 1 and the same ell_comps (bit-identical in the test).
So a ZERO-CORE elliptical dPIE is the library SIE with b = b0 (an existing solver family, with its member-centre test
and proven-faint class) plus the smooth, regular piece -b0 PIE(rs); a CORED one is +K PIE(ra) - K PIE(rs). The JAX
solver represents an elliptical dPIE as these two stacked entries (family "sie" and/or the new family "pie", with a
signed amplitude), so every bound is the triangle inequality over the two pieces.

The library's own formula (log of a complex ratio) has a removable 0/0 at x' = 0, y' = 2 c sqrt(eps) for c = ra and
c = rs (NaN exactly there, error ~ 1e-15 K c / delta at distance delta), and NaN at a zero-core centre. The form
above has neither; the library defect is reported in results/elliptical_summary.md, not worked round in the library.

Bounds for one unit PIE(c), amplitude |amp| (all in physical units; t = r / c, r = distance from the centre)
----------------------------------------------------------------------------------------------------------------
alpha_c(x) = alpha_1(x / c) (degree 0 in (x, c)), so D alpha_c = D alpha_1 / c, D^2 alpha_c = D^2 alpha_1 / c^2.
  C2  M(d) = |amp| m(q, d / c) / c^2,   m(q, t) >= sup_{|x| >= t, |u| = 1} |D^2 alpha_1(x)[u, u]|  (TABLE)
  C1  L(d) = |amp| l(q, d / c) / c,     l(q, t) >= sup_{|x| >= t} ||D alpha_1(x)||                 (TABLE)
  C0  A(T) = |amp| min(C_A(q), l(q, 0) D / c)   (CLOSED FORM given the SIE constant C_A(q) of the existing table:
      component by component |alpha_PIE(c)(x)| <= |alpha_SIE(x)| because psi_c + s >= psi_0 and psi_c + q^2 s >= psi_0
      and arctan, arctanh are odd and increasing; and alpha(0) = 0 with ||D alpha|| <= l(q, 0) / c.)
The tables m, l are computed from EXACT autodiff derivatives (jax.hessian / jacfwd of the form above) on a grid of
q nodes (log-uniform, Q_MIN .. 1) x t nodes (t = 0 and log-uniform T_LO .. T_HI, ratio T_RHO) x position angles
(N_PHI in a quadrant; the profile is symmetric under x' -> -x', y' -> -y'). The direction sup is exact up to a proven
margin (sampled at N_DIR directions of 2 theta, plus ||B|| pi / N_DIR, B the 2 x 2 matrix of the cos 2 theta, sin 2 theta
coefficients). Safety factors, all from the computed tables: per (q, t) node exp(max adjacent log ratio over position
angle); per q row exp(2 max adjacent log ratio over t) (between t nodes, as bounds.RadialTable); per q interval
max(two rows) exp(|log ratio|) elementwise (as the SIE q-table); and a global TABLE_SAFETY = 1.01. Monotone envelope:
reverse cumulative max over t (sup over r >= d). Beyond T_HI the last node is used (assumes the values decrease
beyond t = T_HI, as bounds.py assumes beyond its X_HI; checked on the last nodes when the table is built).
q < Q_MIN gives inf (every triangle kept; overflow flag).

Noise: |alpha_B - alpha_exact| <= 64 eps |amp| C_A(q) per piece (measured in test_elliptical.py against mpmath).
"""

from __future__ import annotations

import sys as _sys  # noqa: E402  (autolens_profiling: the harness folder holds _paths.py)

_sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import _paths  # noqa: E402,F401  (harness, prototype/ and _oracle on sys.path)

import math
from pathlib import Path

import numpy as np

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

EPS = float(np.finfo(float).eps)
HERE = Path(__file__).resolve().parent
PIE_TABLE_FILE = __import__("_paths").RESULTS / "elliptical_tables.npz"

Q_MIN = 0.2
N_Q = 161
T_LO, T_HI, T_RHO = 1e-4, 1e8, 1.01
N_T = int(math.ceil(math.log(T_HI / T_LO) / math.log(T_RHO))) + 2  # node 0 is t = 0
N_PHI = 721
N_DIR = 36
TABLE_SAFETY = 1.01
NOISE_FACTOR = 64.0
MIN_ELLIP, MAX_ELLIP = 1e-5, 0.99999  # the library's _ellip clip


def t_nodes():
    t = np.zeros(N_T)
    t[1:] = T_LO * T_RHO ** np.arange(N_T - 1)
    return t


def q_nodes():
    return np.exp(np.linspace(math.log(Q_MIN), 0.0, N_Q))


# ============================================================================ deflection
def pie_frame(dy, dx, q, c, amp, xp=jnp):
    """Unit-core-c cored isothermal ellipsoid (K&K PIE, b0 = amp) in the profile frame: (alpha_y', alpha_x').
    c > 0 (regular everywhere). Matches the library's _ci05 x amp to round-off (test_elliptical.py)."""
    s = 2.0 * c / (1.0 + q)
    e2 = 1.0 - q * q
    small = e2 < 1.0e-4
    e = xp.sqrt(xp.where(small, 1.0, e2))
    psi = xp.sqrt(q * q * (s * s + dx * dx) + dy * dy)
    zy = dy / (psi + q * q * s)
    zx = dx / (psi + s)
    A = amp * 2.0 * q / (1.0 + q)
    ay = A * xp.arctanh(xp.where(small, 0.0, e * zy)) / e
    ax = A * xp.arctan(xp.where(small, 0.0, e * zx)) / e
    uy, ux = e2 * zy * zy, -e2 * zx * zx
    sy = zy * (1.0 + uy * (1.0 / 3.0 + uy * (1.0 / 5.0 + uy / 7.0)))
    sx = zx * (1.0 + ux * (1.0 / 3.0 + ux * (1.0 / 5.0 + ux / 7.0)))
    return xp.where(small, A * sy, ay), xp.where(small, A * sx, ax)


def pie_frame_mp(dy, dx, q, c, amp, dps=60):
    """mpmath reference of pie_frame (exact arithmetic on the floating-point inputs)."""
    import mpmath as mp

    mp.mp.dps = dps
    q, c, dy, dx, amp = (mp.mpf(float(v)) for v in (q, c, dy, dx, amp))
    s = 2 * c / (1 + q)
    e = mp.sqrt(1 - q * q)
    psi = mp.sqrt(q * q * (s * s + dx * dx) + dy * dy)
    A = amp * 2 * q / ((1 + q) * e)
    return A * mp.atanh(e * dy / (psi + q * q * s)), A * mp.atan(e * dx / (psi + s))


def pie_defl(c_yx, q, phi_deg, core, amp, X, xp=jnp):
    """Stacked PIE pieces: c_yx (n,2), q, phi_deg, core, amp (n,) at X (N,2) -> (n, N, 2) (y, x)."""
    y, x = X[None, :, 0], X[None, :, 1]
    dy, dx = y - c_yx[:, None, 0], x - c_yx[:, None, 1]
    ph = xp.deg2rad(phi_deg)[:, None]
    cs, sn = xp.cos(ph), xp.sin(ph)
    xr = cs * dx + sn * dy
    yr = -sn * dx + cs * dy
    ay, ax = pie_frame(yr, xr, q[:, None], core[:, None], amp[:, None], xp=xp)
    return xp.stack([sn * ax + cs * ay, cs * ax - sn * ay], -1)


def ellip_q_phi(ell_comps):
    """(eps_clipped, q, phi_deg) exactly as the library's dPIEMassB0 (_ellip clip; angle from ell_comps)."""
    import autogalaxy.convert as conv

    e1, e2 = float(ell_comps[0]), float(ell_comps[1])
    eps = min(max(math.hypot(e1, e2), MIN_ELLIP), MAX_ELLIP)
    q = (1.0 - eps) / (1.0 + eps)
    _, ang = conv.axis_ratio_and_angle_from(ell_comps=(e1, e2), xp=np)
    return eps, q, float(ang)


def pieces_of(profile):
    """Decomposition of an elliptical dPIE profile object into stacked pieces.

    Returns a list of dicts {"family": "sie"|"pie", ...}: zero-core -> [sie(b = b0), pie(core rs, amp -b0)];
    cored -> [pie(core ra, amp K), pie(core rs, amp -K)]. Refuses (ValueError) outside 0 <= ra < rs, b0 > 0."""
    ra, rs, b0 = float(profile.ra), float(profile.rs), float(profile.b0)
    # phase 5: ra > rs is a valid positive-mass profile (K < 0 flips both pieces; the bounds use |amp|); ra == rs is NaN
    if not (
        ra >= 0.0 and rs > 0.0 and ra != rs and b0 > 0 and math.isfinite(rs) and math.isfinite(ra)
    ):
        raise ValueError(f"elliptical dPIE outside the supported range: ra={ra} rs={rs} b0={b0}")
    eps, q, phi = ellip_q_phi(profile.ell_comps)
    c = (float(profile.centre[0]), float(profile.centre[1]))
    if ra == 0.0:
        return [
            {"family": "sie", "c": c, "b": b0, "q": q, "phi": phi},
            {"family": "pie", "c": c, "q": q, "phi": phi, "core": rs, "amp": -b0},
        ]
    K = b0 * rs / (rs - ra)
    return [
        {"family": "pie", "c": c, "q": q, "phi": phi, "core": ra, "amp": K},
        {"family": "pie", "c": c, "q": q, "phi": phi, "core": rs, "amp": -K},
    ]


# ============================================================================ tables
def _unit_alpha(pt, q):
    ay, ax = pie_frame(pt[0], pt[1], q, 1.0, 1.0)
    return jnp.stack([ay, ax])


_H = jax.jit(jax.vmap(jax.hessian(_unit_alpha), in_axes=(0, None)))
_J = jax.jit(jax.vmap(jax.jacfwd(_unit_alpha), in_axes=(0, None)))


def _dir_sup(H):
    """sup_{|u|=1} |H[:, u, u]| for H (n, 2 comp, 2, 2) symmetric in the last two: sampled at N_DIR values of
    2 theta plus the proven Lipschitz margin ||B|| pi / N_DIR (v(phi) = a + b cos phi + c sin phi, |v'| <= ||B||)."""
    a = 0.5 * (H[:, :, 0, 0] + H[:, :, 1, 1])
    b = 0.5 * (H[:, :, 0, 0] - H[:, :, 1, 1])
    cc = H[:, :, 0, 1]
    ph = np.linspace(0.0, 2 * np.pi, N_DIR, endpoint=False)
    best = np.zeros(H.shape[0])
    for p in ph:
        v = a + b * math.cos(p) + cc * math.sin(p)
        best = np.maximum(best, np.hypot(v[:, 0], v[:, 1]))
    # ||B||_2 for B = [b c] (2x2): sqrt of the largest eigenvalue of B B^T
    s11 = (b * b).sum(1)
    s22 = (cc * cc).sum(1)
    s12 = (b * cc).sum(1)
    tr, det = s11 + s22, s11 * s22 - s12 * s12
    nB = np.sqrt(0.5 * (tr + np.sqrt(np.maximum(tr * tr - 4 * det, 0.0))))
    return best + nB * np.pi / N_DIR


def _row(q, t, n_phi=N_PHI, chunk=400_000):
    """Per t node (sup over the quadrant of position angles) of the direction-sup of D^2 alpha and of ||D alpha||, for
    the unit PIE at axis ratio q. Returns m_t, l_t (N_T,) with the position-angle factor applied, and the factors."""
    phis = np.linspace(0.0, 0.5 * np.pi, n_phi)
    tt, pp = np.meshgrid(t, phis, indexing="ij")
    pts = np.stack([(tt * np.sin(pp)).ravel(), (tt * np.cos(pp)).ravel()], 1)
    M = np.empty(len(pts))
    L = np.empty(len(pts))
    for i in range(0, len(pts), chunk):
        P = jnp.asarray(pts[i : i + chunk])
        H = np.asarray(_H(P, float(q)))
        M[i : i + chunk] = _dir_sup(H)
        J = np.asarray(_J(P, float(q)))
        Js = 0.5 * (J + np.swapaxes(J, 1, 2))
        a_, h_ = (
            0.5 * (Js[:, 0, 0] + Js[:, 1, 1]),
            np.hypot(0.5 * (Js[:, 0, 0] - Js[:, 1, 1]), Js[:, 0, 1]),
        )
        L[i : i + chunk] = np.abs(a_) + h_
    M = M.reshape(tt.shape)
    L = L.reshape(tt.shape)
    out = []
    for V in (M, L):
        pos = (V[:, 1:] > 0) & (V[:, :-1] > 0)  # pairs with a zero (centre, axes) skipped
        with np.errstate(divide="ignore", invalid="ignore"):
            dl = np.abs(np.diff(np.log(np.where(V > 0, V, 1.0)), axis=1))
        lr_phi = np.where(pos, dl, 0.0).max(1)  # (N_T,)
        out.append(V.max(1) * np.exp(lr_phi))
        out.append(float(lr_phi.max()))
    return out[0], out[2], out[1], out[3]


def build_pie_tables(path=PIE_TABLE_FILE, force=False, log=print):
    """m_tab, l_tab of shape (N_Q - 1, N_T) per q interval (monotone in t, all safety factors applied)."""
    if path.exists() and not force:
        return dict(np.load(path))
    import time

    t0 = time.time()
    t = t_nodes()
    t_extra = np.array([1e-6, 1e-5, 3e-5])
    qs = q_nodes()
    m_rows, l_rows, info = [], [], []
    for k, q in enumerate(qs):
        m_t, l_t, lrm_phi, lrl_phi = _row(q, t)
        m_e, l_e, _, _ = _row(q, t_extra)
        m_t[0] = max(m_t[0], m_e.max())  # node 0 covers 0 <= t < T_LO
        l_t[0] = max(l_t[0], l_e.max())
        lr_t = max(
            float(np.abs(np.diff(np.log(m_t[1:]))).max()),
            float(np.abs(np.diff(np.log(l_t[1:]))).max()),
        )
        tail_dec = bool(np.all(np.diff(m_t[-50:]) < 0) and np.all(np.diff(l_t[-50:]) < 0))
        m_up = np.maximum.accumulate(m_t[::-1])[::-1] * math.exp(2 * lr_t)
        l_up = np.maximum.accumulate(l_t[::-1])[::-1] * math.exp(2 * lr_t)
        m_rows.append(m_up)
        l_rows.append(l_up)
        info.append((q, lrm_phi, lrl_phi, lr_t, tail_dec))
        if k % 20 == 0:
            log(
                f"  q {q:.4f}: phi log-ratio M {lrm_phi:.4f} L {lrl_phi:.4f}, t log-ratio {lr_t:.4f}, tail decreasing {tail_dec}, "
                f"m(0) {m_up[0]:.4g} l(0) {l_up[0]:.4g} ({time.time() - t0:.0f} s)"
            )
    m_rows, l_rows = np.array(m_rows), np.array(l_rows)
    tab = {}
    for name, R in (("m", m_rows), ("l", l_rows)):
        lr_q = np.abs(np.diff(np.log(R), axis=0))
        tab["pie_" + name] = np.maximum(R[:-1], R[1:]) * np.exp(lr_q) * TABLE_SAFETY
        tab["pie_" + name + "_node"] = R
    info = np.array(info, float)
    tab.update(
        pie_q=qs,
        pie_t=t,
        pie_info=info,
        pie_build_s=np.array(time.time() - t0),
        pie_tail_decreasing=np.array(bool(info[:, 4].all())),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **tab)
    return tab


# ============================================================================ bound evaluation (JAX, traced parameters ok)
class PieBounds:
    """Bounds for stacked PIE pieces p = {"c","q","phi","core","amp"} (amp signed; bounds use |amp|)."""

    def __init__(self, tab: dict, sie_CA_fn):
        """sie_CA_fn(q) -> C_A per unit Einstein radius (the existing SIE q-table, per-interval conservative)."""
        self.m_np = np.asarray(
            tab["pie_m"]
        )  # numpy: converted inside each trace (no leaked tracers)
        self.l_np = np.asarray(tab["pie_l"])
        self.lnq0 = float(np.log(tab["pie_q"][0]))
        self.dlnq = float(np.log(tab["pie_q"][1]) - np.log(tab["pie_q"][0]))
        self.nq = len(tab["pie_q"])
        self.sie_CA_fn = sie_CA_fn
        self.log_rho = math.log(T_RHO)

    def _iq(self, q):
        i = jnp.floor((jnp.log(jnp.maximum(q, 1e-300)) - self.lnq0) / self.dlnq)
        return jnp.clip(i, 0, self.nq - 2).astype(jnp.int32)

    def _it(self, t):
        k = jnp.floor(jnp.log(jnp.maximum(t, 1e-300) / T_LO) / self.log_rho) + 1
        k = jnp.where(t < T_LO, 0, k)
        return jnp.clip(k, 0, N_T - 1).astype(jnp.int32)

    def _bad(self, q):
        return q < Q_MIN * (1 - 1e-12)

    def CA(self, p):
        """sup |alpha_piece| = |amp| C_A(q) (closed form given the SIE table; see module docstring)."""
        return jnp.abs(p["amp"]) * self.sie_CA_fn(p["q"])

    def M_up(self, p, d):
        """(n, N): sup over r >= d of |D^2 alpha_piece[u,u]| for pieces p (n,) at distances d (n, N)."""
        c, a = p["core"][:, None], jnp.abs(p["amp"])[:, None]
        iq = self._iq(p["q"])[:, None]
        v = jnp.asarray(self.m_np)[iq, self._it(d / c)]
        return jnp.where(self._bad(p["q"])[:, None], jnp.inf, a * v / (c * c))

    def L_up(self, p, d):
        c, a = p["core"][:, None], jnp.abs(p["amp"])[:, None]
        iq = self._iq(p["q"])[:, None]
        v = jnp.asarray(self.l_np)[iq, self._it(d / c)]
        return jnp.where(self._bad(p["q"])[:, None], jnp.inf, a * v / c)

    def eps(self, p, d, D, R, s):
        """min(C2, C1, C0) per piece and triangle: d, D (n, N) distance range, R circumradius, s side."""
        c, a = p["core"][:, None], jnp.abs(p["amp"])[:, None]
        M = self.M_up(p, d)
        L = self.L_up(p, d)
        l0 = self.L_up(p, jnp.zeros_like(d))  # global sup ||D alpha|| (node 0)
        A = jnp.minimum(self.CA(p)[:, None], l0 * D)
        A = jnp.where(self._bad(p["q"])[:, None], jnp.inf, A)
        return jnp.minimum(jnp.minimum(M * (R * R / 2), L * s), 2 * A)

    def noise(self, p):
        """(n,) bound on |alpha_B - alpha_exact| per piece at any point, for an exactly represented offset x - c."""
        return NOISE_FACTOR * EPS * self.CA(p)

    def noise_input(self, p, d, xabs):
        """(n, N) input-rounding term (found 2026-11-30 by the larger property test, tiny cores): x - c and the rotation
        are rounded, i.e. alpha is evaluated at a point displaced by <= 8 eps (|x| + |c|); the error is <= L_up(d) times
        that, L_up the Lipschitz envelope beyond d <= the distance of every evaluated point. xabs >= |x| + |c|."""
        return self.L_up(p, d) * 8.0 * EPS * xabs
