# RESEARCH PROTOTYPE (point_solver_robust, 2026-11-28 to 2026-12-03), not library code: kept because it is the
# code the evidence in results/cluster/image_plane/point_solver/ was produced with. The library version is
# al.CertifiedPointSolver (PyAutoLens#909). See scripts/cluster/image_plane/point_solver/README.md.
"""Elliptical NFW: an accurate Jacobian D alpha (2026-12-02, follow-up to nfw_elliptical.py).

Why. The stable kernel (nfw_elliptical.nfw_frame) returns alpha to a few ulp everywhere, but autodiff of it is NOT
accurate next to a focus: alpha* = 4 N / (z^2 - e^2) with N and z^2 - e^2 both O(delta) (delta = distance to the
focus); differentiating the quotient needs N' (z^2 - e^2) - N (2 z) to O(delta^2) from O(delta) pieces, so the
Jacobian carries an error ~ eps / delta (and the Hessian ~ eps / delta^3).

Fix. A Jacobian from Keeton's (2001) 1-D integrals, which are regular at the foci (the focus is an interior point of
the homoeoid xi = e < 1 and the integrands do not see it):

    d alpha_x / dx = 2 q x^2 K0 + q J0,   d alpha_y / dy = 2 q y^2 K2 + q J1,   d alpha_x / dy = d alpha_y / dx = 2 q x y K1,
    J_n = int_0^1 kappa(xi(u)) / w^(n+1/2) du,   K_n = int_0^1 u kappa'(xi(u)^2) / w^(n+1/2) du,
    w = 1 - (1 - q^2) u,  xi(u)^2 = u (x^2 + y^2 / w),  kappa = 2 g(xi),  kappa'(xi^2) = g'(xi) / xi   (kappa_s = r_s = 1)

evaluated with a FIXED tanh-sinh rule (N_QUAD nodes; differentiable in x, y and q, so it works under jit, vmap and a
further derivative). It is used wherever xi < XI_Q (this contains both foci for every q, and the band 0.9 < xi < 1.1
where autodiff of the stable form's 1/s factors is also inaccurate: 2.7e-13 relative at xi = 0.991, measured);
beyond, the autodiff Jacobian of the closed form is used (no focus, no switch there; error measured in
test_nfw_elliptical_jac.py). Both are exposed through
`jax.custom_jvp` on the frame function, so `jax.jacfwd` / `jax.jacrev` of `nfw_defl_j` return them; the VALUE is the
stable kernel's, bit for bit.

At the exact centre D alpha is infinite (kappa ~ 2 ln(1/r)); within R_TINY = 1e-80 r_s of it (where a second autodiff of the
closed form overflows) the rule returns the Jacobian at 1e-80 r_s on the x' axis (kappa there 367 kappa_s, |mu| of
order 1e-5 / kappa_s^2; the true mu is 0). A certificate must not use it: the C2 / ball envelopes are infinite within
1e-14 r_s of the centre anyway.
"""

from __future__ import annotations

import sys as _sys  # noqa: E402  (autolens_profiling: the harness folder holds _paths.py)

_sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import _paths  # noqa: E402,F401  (harness, prototype/ and _oracle on sys.path)

import math

import numpy as np

import jax
import jax.numpy as jnp

import nfw_elliptical as NE

jax.config.update("jax_enable_x64", True)

R_TINY = 1e-80  # within R_TINY of the centre the Jacobian at (R_TINY, 0) is returned (convention, see docstring)
XI_Q = (
    2.0  # quadrature Jacobian for xi < XI_Q (module docstring); autodiff of the closed form beyond
)
RHO_F = 0.3  # (reporting only) 'near a focus' = within RHO_F * max(e, 0.05) r_s
H_QUAD, T_QUAD = (
    1.0 / 20.0,
    4.2,
)  # 169 nodes (symmetric integer grid); tuned against jac_mp: <= 7e-16 relative
SIG_G = 0.3  # series for g, g' when |1 - xi^2| < SIG_G
N_GSER = 48


def _ts_nodes():
    K = int(round(T_QUAD / H_QUAD))
    t = np.arange(-K, K + 1) * H_QUAD
    s = 0.5 * np.pi * np.sinh(t)
    u = 1.0 / (1.0 + np.exp(-2.0 * s))  # (1 + tanh s) / 2, accurate near 0
    w = H_QUAD * 0.5 * np.pi * np.cosh(t) / (2.0 * np.cosh(s) ** 2)
    keep = (u > 0) & (w > 0)
    return u[keep], w[keep]


U_Q, W_Q = _ts_nodes()
N_QUAD = len(U_Q)


# ============================================================================ g(xi), g'(xi), stable for xi in (0, inf)
def g_and_dg(xi, xp=jnp):
    """NFW g(x) = (1 - F(x)) / (x^2 - 1) and g'(x); series in sigma = 1 - x^2 for |sigma| < SIG_G."""
    sig = (1.0 - xi) * (1.0 + xi)
    sn = xp.clip(sig, -SIG_G, SIG_G)
    g = 0.0 * sn
    dgs = 0.0 * sn  # dg / d sigma
    for k in range(N_GSER, 0, -1):  # g = sum_{k>=1} sigma^(k-1)/(2k+1)
        g = g * sn + 1.0 / (2.0 * k + 1.0)
    for k in range(N_GSER, 1, -1):  # dg/dsigma = sum_{k>=2} (k-1) sigma^(k-2)/(2k+1)
        dgs = dgs * sn + (k - 1.0) / (2.0 * k + 1.0)
    xs = xp.where(xp.abs(sig) < SIG_G, 1.0, xi)  # double-where: the closed form never sees xi ~ 1
    xs = xp.where(
        xs < 1.0, xp.minimum(xs, math.sqrt(1 - SIG_G)), xp.maximum(xs, math.sqrt(1 + SIG_G))
    )
    sgc = (1.0 - xs) * (1.0 + xs)
    sl = xp.sqrt(xp.abs(sgc))
    F_lo = xp.log((1.0 + sl) / xs) / sl  # arccosh(1/x)/sqrt(1-x^2), x < 1
    F_hi = xp.arctan(sl) / sl  # arccos(1/x)/sqrt(x^2-1) = arctan(sqrt(x^2-1))/sqrt(x^2-1)
    F = xp.where(sgc > 0, F_lo, F_hi)
    gc = (1.0 - F) / (xs * xs - 1.0)
    dgc = (-(1.0 - xs * xs * F) / xs - 2.0 * xs * (1.0 - F)) / (xs * xs - 1.0) ** 2
    ser = xp.abs(sig) < SIG_G
    return xp.where(ser, g, gc), xp.where(ser, -2.0 * xi * dgs, dgc)


def jac_quad(x1, x2, q, xp=jnp):
    """(J11, J12, J21, J22) = d(alpha_x', alpha_y')/d(x1, x2) of the unit profile by Keeton's integrals (fixed tanh-sinh).
    Regular at the foci; used for xi < XI_Q (tested down to r = 1e-79 r_s)."""
    e2 = (1.0 - q) * (1.0 + q)
    u = xp.asarray(U_Q)
    wq = xp.asarray(W_Q)
    X1, X2, Q, E2 = (v[..., None] for v in (x1, x2, q + 0.0 * x1, e2 + 0.0 * x1))
    w = 1.0 - E2 * u
    xi2 = u * (X1 * X1 + X2 * X2 / w)
    xi = xp.sqrt(xi2)
    g, dg = g_and_dg(xi, xp)
    kap = 2.0 * g
    dkap = dg / xi  # d kappa / d(xi^2) = 2 g'(xi) / (2 xi)
    sw = xp.sqrt(w)
    J0 = (wq * kap / sw).sum(-1)
    J1 = (wq * kap / (w * sw)).sum(-1)
    uk = wq * u * dkap
    K0 = (uk / sw).sum(-1)
    K1 = (uk / (w * sw)).sum(-1)
    K2 = (uk / (w * w * sw)).sum(-1)
    q_ = q + 0.0 * x1
    j11 = 2.0 * q_ * x1 * x1 * K0 + q_ * J0
    j22 = 2.0 * q_ * x2 * x2 * K2 + q_ * J1
    j12 = 2.0 * q_ * x1 * x2 * K1
    return j11, j12, j12, j22


def _near_focus(x1, x2, q, xp=jnp):
    e = xp.sqrt((1.0 - q) * (1.0 + q))
    d = xp.minimum(xp.hypot(x1 - e, x2), xp.hypot(x1 + e, x2))
    return (d < RHO_F * xp.maximum(e, 0.05)) & (e > 0), d


# ============================================================================ custom JVP: value = stable kernel
def _raw(x1, x2, q):
    return NE.nfw_frame(x1, x2, q, xp=jnp)


@jax.custom_jvp
def nfw_frame_j(x1, x2, q):
    """Same values as nfw_elliptical.nfw_frame (bit for bit); derivatives: module docstring."""
    return _raw(x1, x2, q)


@nfw_frame_j.defjvp
def _nfw_frame_j_jvp(primals, tangents):
    x1, x2, q = primals
    t1, t2, tq = tangents
    x1, x2, q = jnp.broadcast_arrays(*(jnp.asarray(v, jnp.float64) for v in (x1, x2, q)))
    t1, t2, tq = (jnp.broadcast_to(jnp.asarray(t, jnp.float64), x1.shape) for t in (t1, t2, tq))
    out = _raw(x1, x2, q)
    centre = jnp.maximum(jnp.abs(x1), jnp.abs(x2)) < R_TINY  # incl. the exact centre
    r = NE._norm(x1, x2, jnp)
    ur = jnp.where(r > 0, x2 / jnp.where(r > 0, r, 1.0), 0.0)
    xi = r * jnp.sqrt(1.0 + ur * ur * (1.0 - q * q) / (q * q))
    near = (xi < XI_Q) & ~centre
    # far branch: autodiff of the closed form (on safe inputs inside the near region and at the centre)
    f1 = jnp.where(near, 3.0, jnp.where(centre, R_TINY, x1))
    f2 = jnp.where(near, 0.0, jnp.where(centre, 0.0, x2))
    _, (fx_t, fy_t) = jax.jvp(_raw, (f1, f2, q), (t1, t2, tq))
    # near branch: quadrature Jacobian in x, autodiff of the closed form in q (q-derivatives are not certified)
    n1 = jnp.where(near, x1, 0.5)
    n2 = jnp.where(near, x2, 0.3)
    j11, j12, j21, j22 = jac_quad(n1, n2, q)
    _, (qx_t, qy_t) = jax.jvp(_raw, (n1, n2, q), (jnp.zeros_like(t1), jnp.zeros_like(t2), tq))
    nx_t = j11 * t1 + j12 * t2 + qx_t
    ny_t = j21 * t1 + j22 * t2 + qy_t
    return out, (jnp.where(near, nx_t, fx_t), jnp.where(near, ny_t, fy_t))


def nfw_defl_j(c_yx, q, phi_deg, ks, rs, X, xp=jnp):
    """nfw_elliptical.nfw_defl (same values) with the accurate Jacobian under JAX autodiff (xp = jnp only for
    derivatives; xp = np evaluates the plain kernel)."""
    if xp is np:
        return NE.nfw_defl(c_yx, q, phi_deg, ks, rs, X, xp=np)
    y, x = X[None, :, 0], X[None, :, 1]
    dy, dx = y - c_yx[:, None, 0], x - c_yx[:, None, 1]
    ph = jnp.deg2rad(phi_deg)[:, None]
    cs, sn = jnp.cos(ph), jnp.sin(ph)
    rsb = rs[:, None]
    xr = (cs * dx + sn * dy) / rsb
    yr = (-sn * dx + cs * dy) / rsb
    ax, ay = nfw_frame_j(xr, yr, jnp.broadcast_to(q[:, None], xr.shape))
    amp = (ks * rs)[:, None]
    ax, ay = amp * ax, amp * ay
    return jnp.stack([sn * ax + cs * ay, cs * ax - sn * ay], -1)


# ============================================================================ mpmath references
def alpha_mp_closed(x1, x2, q, mp):
    """HK24 closed form in complex form, alpha* = 4 N / (z^2 - e^2), in mpmath at the current precision (kappa_s = r_s
    = 1). Loses ~log10(1/delta) digits next to a focus: run at >= 50 digits."""
    x1, x2, q = mp.mpf(x1), mp.mpf(x2), mp.mpf(q)
    e2 = 1 - q * q
    z = mp.mpc(x1, x2)
    xi = mp.sqrt(x1 * x1 + x2 * x2 / (q * q))
    sig = 1 - xi * xi
    if abs(sig) < mp.mpf("1e-8"):
        F = mp.fsum(sig**k / (2 * k + 1) for k in range(0, 40))
    elif sig > 0:
        F = mp.acosh(1 / xi) / mp.sqrt(sig)
    else:
        F = mp.acos(1 / xi) / mp.sqrt(-sig)
    den = q * x1 * x1 + x2 * x2
    f3 = mp.atan(x1 * x2 * (1 - q) / den) if den != 0 else mp.mpf(0)
    A = mp.mpc(q * q * x1, x2)
    N = F * A + q * z * (mp.log(abs(z)) - mp.log(1 + q) - mp.mpc(0, 1) * f3)
    a = 4 * N / (z * z - e2)
    return a.real, -a.imag


def jac_mp(x1, x2, q, dps=60):
    """D alpha of the unit profile at (x1, x2) (frame) by 4th-order central differences of alpha_mp_closed at dps digits,
    step h = 1e-10 min(r, 1) (the function is analytic within r of the point). Returns 2x2 (rows alpha_x, alpha_y)."""
    import mpmath as mp

    mp.mp.dps = dps
    x1m, x2m = mp.mpf(float(x1)), mp.mpf(float(x2))
    r = mp.sqrt(x1m * x1m + x2m * x2m)
    h = mp.mpf("1e-10") * min(r, mp.mpf(1))
    J = [[None, None], [None, None]]
    for j, (dx1, dx2) in enumerate(((h, 0), (0, h))):
        f = lambda k: alpha_mp_closed(x1m + k * dx1, x2m + k * dx2, float(q), mp)
        fp1, fm1, fp2, fm2 = f(1), f(-1), f(2), f(-2)
        for i in range(2):
            J[i][j] = (8 * (fp1[i] - fm1[i]) - (fp2[i] - fm2[i])) / (12 * h)
    return [[float(J[0][0]), float(J[0][1])], [float(J[1][0]), float(J[1][1])]]


def jac_keeton_mp(x1, x2, q, dps=32):
    """Independent reference: Keeton's J / K integrals in mpmath (slow; for cross-checking jac_mp)."""
    import mpmath as mp

    mp.mp.dps = dps
    x, y, q = mp.mpf(float(x1)), mp.mpf(float(x2)), mp.mpf(float(q))
    e2 = 1 - q * q

    def xi(u):
        return mp.sqrt(u * (x * x + y * y / (1 - e2 * u)))

    def g(a):
        return NE._g_mp(a, mp)

    def dkap(u):  # d kappa / d xi^2 = g'(xi)/xi, g' by mp.diff at high precision
        a = xi(u)
        with mp.workdps(dps + 20):
            return mp.diff(lambda t: g(t), a) / a

    def kap(u):
        return 2 * g(xi(u)) if u > 0 else mp.mpf(0)

    pts = [mp.mpf(0), mp.mpf(1)]
    J0 = mp.quad(lambda u: kap(u) / mp.sqrt(1 - e2 * u), pts)
    J1 = mp.quad(lambda u: kap(u) / (1 - e2 * u) ** mp.mpf(1.5), pts)
    K = [
        mp.quad(lambda u, n=n: u * dkap(u) / (1 - e2 * u) ** (n + mp.mpf(0.5)), pts)
        for n in range(3)
    ]
    return [
        [float(2 * q * x * x * K[0] + q * J0), float(2 * q * x * y * K[1])],
        [float(2 * q * x * y * K[1]), float(2 * q * y * y * K[2] + q * J1)],
    ]
