# RESEARCH PROTOTYPE (point_solver_robust, 2026-11-28 to 2026-12-03), not library code: kept because it is the
# code the evidence in results/cluster/image_plane/point_solver/ was produced with. The library version is
# al.CertifiedPointSolver (PyAutoLens#909). See scripts/cluster/image_plane/point_solver/README.md.
"""Elliptical NFW (al.mp.NFW, inner slope 1) for the certified solvers: a stable deflection kernel (2026-12-02).

Convention (checked against the library to round-off in test_nfw_elliptical.py)
-------------------------------------------------------------------------------
The library's ``NFW`` (PyAutoGalaxy ``dark/nfw.py``, Heyrovsky & Karamazov 2024 eqs. 30-31) has the convergence
kappa = 2 kappa_s g(xi / r_s) with the elliptical radius HELD ON THE MAJOR AXIS, xi^2 = x'^2 + y'^2 / q^2 (x' along the
major axis), q = (1 - eps) / (1 + eps), eps = |ell_comps| (no clip), and the HK24 eccentricity e = sqrt(1 - q^2) =
2 sqrt(eps) / (1 + eps). Position angle as every library profile (``convert.axis_ratio_and_angle_from``).

Complex form of the library's closed form (derived here; equal to the library's eqs. term by term)
--------------------------------------------------------------------------------------------------
In units of r_s, z = x1 + i x2 (frame), alpha* = alpha_x - i alpha_y:

    alpha* = 4 kappa_s N(z) / (z^2 - e^2),
    N = F(xi) A + q z [ln|z| - ln(1 + q) - i f3],   A = q^2 x1 + i x2 (= z - e^2 x1),
    f3 = arctan(x1 x2 (1 - q) / (q x1^2 + x2^2)),  F(xi) = arccosh(1/xi)/sqrt(1 - xi^2)  (arccos/sqrt(xi^2-1), xi > 1).

The library multiplies through by conj(z^2 - e^2) and divides by |z^2 - e^2|^2 = ((x1-e)^2+x2^2)((x1+e)^2+x2^2): its
prefactor. z = +-e (the foci of the homoeoid xi = 1, at (+-e r_s, 0) in the frame) make z^2 - e^2 = 0;
N vanishes there too (F(e) = ln((1+q)/e)/q), so the singularity is removable, but N is formed as a sum of O(1) terms
that cancel, so the library loses all digits there (NaN or garbage at the focus).

Stable form (no cancellation; this module)
------------------------------------------
With s = sqrt(1 - xi^2), lambda = ln(xi / |z|) = (1/2) log1p(e^2 x2^2 / (q^2 |z|^2)), Ds = s - q = (e^2 - xi^2)/(s + q),
DPsi = ln(1+s)/s - ln(1+q)/q = [q log1p(Ds / (1 + q)) - Ds ln(1 + q)] / (q s), the identity

    N = [ln(xi) Ds / (q s) + DPsi] A - i (e^2 x2 / q) ln(xi / (1 + q)) - q z (lambda + i f3)

holds exactly for xi < 1 (substitute F = [ln(1+s) - ln xi]/s, ln|z| = ln xi - lambda and use q^2 + e^2 = 1). Every term
is a product of a factor that vanishes at BOTH foci (Ds, DPsi: xi = e; x2; lambda, f3: x2 = 0) with a smooth one, and
every difference is formed from exactly computed small quantities (xi^2 - e^2 = (x1 - e)(x1 + e) + x2^2/q^2), so N is
computed to a few ulp of its own size, O(|z -+ e|), and z^2 - e^2 = (z - e)(z + e) likewise: the quotient is accurate to
round-off up to the foci. The same form is the cancellation-free one at the centre (every term is O(e^2 |z| ln) or
O(|z|^3 ln), the size of N there) and for q -> 1 (it reduces to the cancellation-free spherical h(x) at e = 0, so the
spherical NFW needs no special case). At the foci exactly (0/0 in floating point) the limit is used:

    alpha(+-e) = +-(2 e / q) [ln((1 + q)/e) - q / (1 + q)] kappa_s r_s  along x' (alpha_y' = 0)

(on the x'-axis N = k q^2 x1 and z^2 - e^2 = xi^2 - e^2, with k / (xi^2 - e^2) -> -ln(e)/(2 q^3) - Psi'(q)/(2 q), Psi(t) = ln(1+t)/t).
For s <= S_SW (xi >= 0.995) the plain closed form N above is used (the foci are at s = q >= 0.2 inside the supported
range, so the plain form there is >= 0.015 r_s from a focus; F near xi = 1 by its series). At z = 0: alpha = 0.

Units: alpha_phys(x) = kappa_s r_s alpha_unit((x - c)/r_s) with alpha_unit the kappa_s = 1, r_s = 1 profile.
"""

from __future__ import annotations

import math

import numpy as np

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

EPS = float(np.finfo(float).eps)
S_SW = 0.1  # stable form for s = sqrt(1 - xi^2) > S_SW, plain closed form otherwise
SIG_SER = 0.1  # F(xi) series for |1 - xi^2| < SIG_SER (plain branch)
N_SER = 26


# ============================================================================ parameters
def q_e2_phi(ell_comps):
    """(q, e2 = 1 - q^2, phi_deg) exactly as the library's NFW: eps = |ell_comps| (no clip), q = (1-eps)/(1+eps),
    e2 = 4 eps / (1 + eps)^2 (= e_hk24^2), angle from convert.axis_ratio_and_angle_from."""
    import autogalaxy.convert as conv

    e1, e2c = float(ell_comps[0]), float(ell_comps[1])
    eps = math.hypot(e1, e2c)
    q = (1.0 - eps) / (1.0 + eps)
    e2 = 4.0 * eps / (1.0 + eps) ** 2
    if eps == 0.0:
        return 1.0, 0.0, 0.0
    _, ang = conv.axis_ratio_and_angle_from(ell_comps=(e1, e2c), xp=np)
    return q, e2, float(ang)


def params_of(profile):
    """Stacked-parameter dict for one library NFW / NFWSph (inner slope 1): c, q, phi, ks, rs."""
    if abs(float(getattr(profile, "inner_slope", 1.0)) - 1.0) > 1e-12:
        raise ValueError("inner_slope != 1")
    q, _, phi = q_e2_phi(getattr(profile, "ell_comps", (0.0, 0.0)))
    return {
        "c": (float(profile.centre[0]), float(profile.centre[1])),
        "q": q,
        "phi": phi,
        "ks": float(profile.kappa_s),
        "rs": float(profile.scale_radius),
    }


# ============================================================================ kernel
def _F_plain(xi, xp):
    """F(xi) for xi >= sqrt(1 - S_SW^2) (> 0.99): series near 1, arctanh / arctan otherwise."""
    sig = (1.0 - xi) * (1.0 + xi)
    sn = xp.clip(sig, -SIG_SER, SIG_SER)
    f = 1.0 / (2.0 * N_SER + 1.0)
    for k in range(N_SER - 1, -1, -1):
        f = f * sn + 1.0 / (2.0 * k + 1.0)
    sl = xp.sqrt(xp.maximum(sig, SIG_SER))
    f_lo = xp.arctanh(xp.minimum(sl, 1.0 - 1e-16)) / sl
    tg = xp.sqrt(xp.maximum(-sig, SIG_SER))
    f_hi = xp.arctan(tg) / tg
    return xp.where(xp.abs(sig) < SIG_SER, f, xp.where(sig > 0, f_lo, f_hi))


def _norm(x1, x2, xp):
    """|z|; the plain sqrt(x1^2 + x2^2) wherever x1^2 + x2^2 does not underflow (so values are unchanged there), a
    scaled form below ~1e-145 (2026-12-02: the plain form underflowed to 0 for |z| < ~1e-154)."""
    r2 = x1 * x1 + x2 * x2
    m = xp.maximum(xp.abs(x1), xp.abs(x2))
    ms = xp.where(m > 0, m, 1.0)
    scaled = ms * xp.sqrt((x1 / ms) ** 2 + (x2 / ms) ** 2)
    return xp.where(r2 > 1e-290, xp.sqrt(xp.where(r2 > 1e-290, r2, 1.0)), scaled)


def _geom(x1, x2, q, e2, xp):
    r = _norm(x1, x2, xp)
    u1, u2 = x1 / r, x2 / r
    lam = 0.5 * xp.log1p(e2 * u2 * u2 / (q * q))  # ln(xi / r)
    xi = r * xp.sqrt(1.0 + e2 * u2 * u2 / (q * q))
    f3 = xp.arctan(u1 * u2 * (e2 / (1.0 + q)) / (q * u1 * u1 + u2 * u2))
    return r, lam, xi, f3


def _n_stable(x1, x2, q, e2, e, xp):
    """(Re N, Im N), cancellation-free form, for s = sqrt(1 - xi^2) > S_SW (module docstring)."""
    r, lam, xi, f3 = _geom(x1, x2, q, e2, xp)
    lnxi = xp.log(r) + lam
    lq1 = xp.log1p(q)
    s = xp.sqrt((1.0 - xi) * (1.0 + xi))
    dxe = (x1 - e) * (x1 + e) + x2 * x2 / (q * q)  # xi^2 - e^2, accurate next to either focus
    ds = -dxe / (s + q)  # s - q
    dpsi = (q * xp.log1p(ds / (1.0 + q)) - ds * lq1) / (q * s)
    k = lnxi * ds / (q * s) + dpsi
    nr = k * q * q * x1 - q * (x1 * lam - x2 * f3)
    ni = k * x2 - (e2 * x2 / q) * (lnxi - lq1) - q * (x2 * lam + x1 * f3)
    return nr, ni


def _n_plain(x1, x2, q, e2, xp):
    """(Re N, Im N), the closed form N = F(xi) A + q z [ln|z| - ln(1+q) - i f3] (used for s <= S_SW)."""
    r, lam, xi, f3 = _geom(x1, x2, q, e2, xp)
    F = _F_plain(xi, xp)
    lr = xp.log(r) - xp.log1p(q)
    nr = q * q * x1 * F + q * (x1 * lr + x2 * f3)
    ni = x2 * F + q * (x2 * lr - x1 * f3)
    return nr, ni


def nfw_frame(x1, x2, q, xp=jnp):
    """Unit elliptical NFW (kappa_s = 1, r_s = 1) in its frame: (alpha_x', alpha_y') at (x1, x2) = (x', y').
    q in (0, 1] (broadcastable). Exactly 0 at the centre; the analytic limit at the foci."""
    e2 = (1.0 - q) * (1.0 + q)
    e = xp.where(
        e2 > 0, xp.sqrt(xp.where(e2 > 0, e2, 1.0)), 0.0
    )  # same value; finite d/dq at q = 1 (2026-12-02)
    is_c = (x1 == 0.0) & (x2 == 0.0)
    is_f = (x2 == 0.0) & (xp.abs(x1) == e) & (e2 > 0)
    bad = is_c | is_f
    x1s = xp.where(bad, 0.5, x1)  # double-where: finite values and gradients at the special points
    x2s = xp.where(bad, 0.5, x2)
    r0 = _norm(x1s, x2s, xp)
    xi0 = r0 * xp.sqrt(1.0 + e2 * (x2s / r0) ** 2 / (q * q))
    stab = (1.0 - xi0) * (1.0 + xi0) > S_SW * S_SW
    # each branch on its own safe inputs (no NaN / inf in the unselected branch, so JAX derivatives stay finite)
    nr_s, ni_s = _n_stable(xp.where(stab, x1s, 0.05), xp.where(stab, x2s, 0.01), q, e2, e, xp)
    nr_p, ni_p = _n_plain(xp.where(stab, 2.0, x1s), xp.where(stab, 1.0, x2s), q, e2, xp)
    nr = xp.where(stab, nr_s, nr_p)
    ni = xp.where(stab, ni_s, ni_p)
    # --- divide by (z - e)(z + e)
    ar, ai = x1s - e, x2s
    br, bi = x1s + e, x2s
    dr = ar * br - ai * bi
    di = ar * bi + ai * br
    # complex division (N)/(D) with scaling (Smith)
    big = xp.abs(dr) >= xp.abs(di)
    t = xp.where(big, di / xp.where(big, dr, 1.0), dr / xp.where(big, 1.0, di))
    den = xp.where(big, dr + di * t, di + dr * t)
    wr = xp.where(big, nr + ni * t, nr * t + ni) / den
    wi = xp.where(big, ni - nr * t, ni * t - nr) / den
    ax = 4.0 * wr
    ay = -4.0 * wi
    # foci: analytic limit
    qq = xp.where(e2 > 0, q, 0.5)
    es = xp.where(e2 > 0, e, 0.5)
    af = (2.0 * es / qq) * (xp.log((1.0 + qq) / es) - qq / (1.0 + qq))
    ax = xp.where(is_c, 0.0, xp.where(is_f, xp.sign(x1) * af, ax))
    ay = xp.where(bad, 0.0, ay)
    return ax, ay


def nfw_defl(c_yx, q, phi_deg, ks, rs, X, xp=jnp):
    """Stacked elliptical NFWs: c_yx (n,2), q, phi_deg, ks, rs (n,) at X (N,2) -> (n, N, 2) (y, x), physical units."""
    y, x = X[None, :, 0], X[None, :, 1]
    dy, dx = y - c_yx[:, None, 0], x - c_yx[:, None, 1]
    ph = xp.deg2rad(phi_deg)[:, None]
    cs, sn = xp.cos(ph), xp.sin(ph)
    rsb = rs[:, None]
    xr = (cs * dx + sn * dy) / rsb
    yr = (-sn * dx + cs * dy) / rsb
    ax, ay = nfw_frame(xr, yr, q[:, None], xp=xp)
    amp = (ks * rs)[:, None]
    ax, ay = amp * ax, amp * ay
    return xp.stack([sn * ax + cs * ay, cs * ax - sn * ay], -1)


def nfw_defl_profile(profile, grid_yx, xp=np):
    """Deflection (N, 2) (y, x) of one library NFW at grid points, via this kernel."""
    p = params_of(profile)
    X = xp.asarray(np.asarray(grid_yx, float).reshape(-1, 2))
    out = nfw_defl(
        xp.asarray([p["c"]], dtype=float),
        xp.asarray([p["q"]]),
        xp.asarray([p["phi"]]),
        xp.asarray([p["ks"]]),
        xp.asarray([p["rs"]]),
        X,
        xp=xp,
    )
    return out[0]


# ============================================================================ independent reference (mpmath)
def _g_mp(a, mp):
    """NFW g(a) = (1 - F(a)) / (a^2 - 1), F = arccosh(1/a)/sqrt(1-a^2) (a < 1), arccos(1/a)/sqrt(a^2-1) (a > 1)."""
    sig = 1 - a * a
    if abs(sig) < mp.mpf("0.01"):
        tot, p = mp.mpf(0), mp.mpf(1)
        for k in range(1, 200):
            term = p / (2 * k + 1)
            tot += term
            p *= sig
            if abs(term) < mp.mpf(10) ** (-mp.mp.dps - 5):
                break
        return tot
    if a < 1:
        F = mp.acosh(1 / a) / mp.sqrt(sig)
    else:
        F = mp.acos(1 / a) / mp.sqrt(-sig)
    return (1 - F) / (a * a - 1)


def nfw_frame_mp(x1, x2, q, dps=40, maxdegree=10):
    """Keeton (2001) 1-D integrals for a homoeoidal kappa(xi), xi^2 = x^2 + y^2/q^2, kappa = 2 g(xi) (kappa_s = 1,
    r_s = 1): alpha_x = q x J0, alpha_y = q y J1, J_n = int_0^1 kappa(xi(u)) du / (1 - (1-q^2) u)^(n+1/2),
    xi(u)^2 = u (x^2 + y^2 / (1 - (1-q^2) u)). Evaluated with mpmath (tanh-sinh), split where xi(u) crosses 1 and
    at log-spaced xi; returns (alpha_x', alpha_y') as mpf."""
    import mpmath as mp

    mp.mp.dps = dps
    x, y, q = mp.mpf(float(x1)), mp.mpf(float(x2)), mp.mpf(float(q))
    if x == 0 and y == 0:
        return mp.mpf(0), mp.mpf(0)
    e2 = 1 - q * q

    def xi(u):
        return mp.sqrt(u * (x * x + y * y / (1 - e2 * u)))

    def kap(u):
        if u == 0:
            return mp.mpf(0)
        return 2 * _g_mp(xi(u), mp)

    # split points: u where xi(u) = 10^k (monotone in u)
    xi1 = xi(mp.mpf(1))
    pts = [mp.mpf(0)]
    for kk in range(-30, 6):
        target = mp.mpf(10) ** kk
        if target >= xi1:
            break
        # solve u (x^2 + y^2/(1 - e2 u)) = t^2: quadratic in u
        a2, b2, t2 = x * x, y * y, target * target
        # u a2 (1 - e2 u) + u b2 = t2 (1 - e2 u)  ->  -e2 a2 u^2 + (a2 + b2 + e2 t2) u - t2 = 0
        A_, B_, C_ = -e2 * a2, a2 + b2 + e2 * t2, -t2
        if A_ == 0:
            u = -C_ / B_
        else:
            disc = mp.sqrt(B_ * B_ - 4 * A_ * C_)
            u = (2 * C_) / (-B_ - disc)  # the root in [0, 1] (stable form)
        if 0 < u < 1:
            pts.append(u)
    pts.append(mp.mpf(1))
    pts = sorted(set(pts))
    J0 = mp.quad(lambda u: kap(u) / mp.sqrt(1 - e2 * u), pts, maxdegree=maxdegree)
    J1 = mp.quad(lambda u: kap(u) / (1 - e2 * u) ** mp.mpf(1.5), pts, maxdegree=maxdegree)
    return q * x * J0, q * y * J1
