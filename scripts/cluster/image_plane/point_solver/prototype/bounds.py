# RESEARCH PROTOTYPE (point_solver_robust, 2026-11-28 to 2026-12-03), not library code: kept because it is the
# code the evidence in results/cluster/image_plane/point_solver/ was produced with. The library version is
# al.CertifiedPointSolver (PyAutoLens#909). See scripts/cluster/image_plane/point_solver/README.md.
"""Per-profile interpolation-error bounds for the Certified (branch and bound) image finder.

Notation
--------
beta(theta) = theta - r_j * sum_p alpha_p(theta), one massive lens plane, r_j = the distance
ratio of source plane j (checked numerically by ``distance_ratio``). For a triangle T with
vertices v_i, circumradius R and longest edge l, let L be the linear interpolant through the
traced vertices. theta is linear, so the interpolation error is e = -r_j sum_p e_p with
e_p(x) = alpha_p(x) - sum_i lambda_i(x) alpha_p(v_i). Three bounds hold for each profile:

  C2   |e_p| <= M_p R^2 / 2,   M_p = sup_{x in T, |u|=1} |D^2 alpha_p(x)[u,u]|_2
       (Taylor with integral remainder at every vertex, sum_i lambda_i (v_i - x) = 0,
       sum_i lambda_i |v_i - x|^2 = R^2 - |x - c|^2; review_guarantees.md section 1).
       By polarisation M_p is also the Lipschitz constant of D alpha_p (spectral norm), which
       the Krawczyk / Kantorovich ball test in solver_certified.py uses.
  C1   |e_p| <= L_p l,         L_p = sup_T ||D alpha_p|| (|alpha(x) - alpha(v_i)| <= L_p |x - v_i|,
       the segment lies in T, and |x - v_i| <= l).
  C0   |e_p| <= 2 A_p,         A_p = sup_T |alpha_p| (|alpha(x) - alpha(v_i)| <= 2 sup |alpha|);
       needs no continuity at all, so it holds for singular centres and for the library's
       NaN / zero guards.
  eps_p(T) = min(C2, C1, C0); the solver's "osc" term is min(C1, C0) (C0 alone is the brief's
  oscillation bound; C1 is added because it is also derivative-free in the second order and
  finite next to, but not on, a singular centre).

Every sup over T is replaced by a MONOTONE ENVELOPE in the distance from the profile centre:
with d = min_{x in T}|x - c|, D = max_{x in T}|x - c|,
  M_p(T) <= M_up(d) = sup_{r >= d} M(r),  L_p(T) <= L_up(d),
  A_p(T) <= min(sup_{r >= d} A(r), sup_{r <= D} A(r)).
Using the value at r = d instead fails for cored profiles (review_guarantees.md section 2);
``mode="pointwise"`` exists only for the ablation.

Spherical profiles (alpha = a(r) r_hat)
---------------------------------------
With kappa(r), kappa'(r), mean convergence kbar = a / r and gamma = kbar - kappa (tangential
shear), the identities a' + a/r = 2 kappa give, for the third-derivative tensor of the
potential, P = T_rrr = a'' = 2 kappa' + 2 gamma / r and Q = T_rtt = a'/r - a/r^2 = -2 gamma / r.
Writing u = cos(psi) r_hat + sin(psi) t_hat and t = cos^2 psi,
  D^2 alpha[u,u] = ((P - Q) t + Q) r_hat + 2 Q cos psi sin psi t_hat,
  |D^2 alpha[u,u]|^2 = F(t) = ((P - Q) t + Q)^2 + 4 Q^2 t (1 - t),
a quadratic in t, maximised in closed form on [0, 1] (``m_from_pq``). SIS check: P = 0,
Q = -b/r^2 gives M = (2/sqrt 3) b / r^2 at t = 1/3 (the review's constant).
D alpha is symmetric with eigenvalues kappa +- gamma, so L = max(|kappa + gamma|, |kappa - gamma|);
A = |a|.

Family status (``STATUS``)
--------------------------
IsothermalSph (SIS)  ANALYTIC: M = (2/sqrt3) b / d^2, L = b / d, A = b; all monotone, closed form.
ExternalShear        ANALYTIC: alpha linear, e_p = 0 exactly.
dPIEMassB0Sph, dPIEMassSph (ra >= 0)
                     pointwise ANALYTIC (kappa, kappa', gamma, a in closed form: the dPIE is
                     b0 rs/(rs - ra) [PIE(ra) - PIE(rs)], PIE(0) = SIS), radial envelope
                     ENVELOPED NUMERICALLY on a 1-D table in x = r/rs (one table per ra/rs;
                     zero-core profiles share one), nodes x = 1e-7 ... 1e4, ratio 1.002, safety
                     factor exp(2 * max adjacent-node log ratio) (about 1.01). No interpolation
                     across parameters: the table is exact for the profile's own ra/rs.
NFWSph / NFWMCRLudlowSph
                     pointwise ANALYTIC (Wright & Brainerd kappa, h(x); evaluated with mpmath at
                     30 digits), radial envelope ENVELOPED NUMERICALLY as above (one universal
                     table in x = r/rs). The library sets alpha = 0 for r < 1e-6 rs (a jump of
                     4 kappa_s rs h(1e-6)/1e-6 ~ 7e-4" for the cluster haloes): C2 and C1 are
                     refused (inf) for d < 1e-6 rs, only C0 is used there.
Isothermal (SIE)     radial dependence ANALYTIC (alpha is homogeneous of degree 0, so M = C_M / r^2,
                     L = C_L / r, A = C_A exactly); the angular constants C_M, C_L, C_A are
                     ENVELOPED NUMERICALLY: the library deflection's D^2 alpha / D alpha from 5-point
                     finite differences (h = 1e-3 b) at 7200 position angles, sup over directions
                     at 1440 angles, safety factor 1.02.
anything else        NO BOUND: status "none"; the solver refuses (flag no_bound).

The tables assume that M, L and A decrease beyond x = 1e4 (true for every family above: the
far fields are point-mass or NFW like). r below the table start (1e-7 rs) is treated as
singular: C2 = C1 = inf.

Implementation noise: ``ProfileBound.noise(r)`` bounds |alpha_library - alpha_exact| (fp64
cancellation next to dPIE / SIE centres, NFW's zero guard below 1e-6 rs); the certified root set is
the exact model's, and the solver adds the noise at every evaluated point (capped at NOISE_CAP for
dPIE / NFW where the solver re-evaluates noisy points with the stable closed form). The solver also
adds an fp64 term for the summed trace.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

EPS = float(np.finfo(float).eps)
X_LO, X_HI, RHO = 1e-7, 1e4, 1.002
_LOG_RHO = math.log(RHO)
_N = int(math.ceil(math.log(X_HI / X_LO) / _LOG_RHO)) + 1
X_GRID = X_LO * RHO ** np.arange(_N)

STATUS = {
    "IsothermalSph": "analytic",
    "ExternalShear": "analytic",
    "dPIEMassB0Sph": "enveloped (pointwise analytic, radial 1-D table)",
    "dPIEMassSph": "enveloped (pointwise analytic, radial 1-D table)",
    "NFWSph": "enveloped (pointwise analytic, radial 1-D table)",
    "NFWMCRLudlowSph": "enveloped (pointwise analytic, radial 1-D table)",
    "Isothermal": "enveloped (radial analytic, angular table)",
}
SIE_SAFETY = 1.02
NOISE_CAP = 1e-9


# ----------------------------------------------------------------------------- spherical algebra
def m_from_pq(P, Q):
    """sup_{|u|=1} |D^2 alpha[u,u]| for a spherical profile from P = T_rrr, Q = T_rtt (closed form)."""
    P = np.asarray(P, float)
    Q = np.asarray(Q, float)
    a = (P - Q) ** 2 - 4 * Q**2
    b = 2 * Q * (P - Q) + 4 * Q**2
    c = Q**2
    best = np.maximum(c, P**2)
    with np.errstate(divide="ignore", invalid="ignore"):
        ts = -b / (2 * a)
        vert = c - b**2 / (4 * a)
    ok = (a < 0) & (ts > 0) & (ts < 1)
    best = np.where(ok, np.maximum(best, vert), best)
    return np.sqrt(best)


def pie_parts(r, c):
    """Unit PIE (B = 1, core c >= 0; c = 0 is the unit SIS): a, kappa, kappa', gamma at r (stable fp64)."""
    r = np.asarray(r, float)
    S = np.sqrt(r * r + c * c)
    a = r / (S + c)
    kap = 0.5 / S
    dkap = -0.5 * r / S**3
    gam = 0.5 * r * r / (S * (S + c) ** 2)
    return a, kap, dkap, gam


def dpie_parts(r, ra, rs, b0):
    """dPIE (library dPIEMassB0Sph form) a, kappa, kappa', gamma: b0 rs/(rs-ra) [PIE(ra) - PIE(rs)].

    The differences are taken in cancellation-free form (large r)."""
    r = np.asarray(r, float)
    K = b0 * rs / (rs - ra)
    Sa = np.sqrt(r * r + ra * ra)
    Ss = np.sqrt(r * r + rs * rs)
    dS = (rs * rs - ra * ra) / (Ss + Sa)  # Ss - Sa
    # a: r/(Sa+ra) - r/(Ss+rs) = r (Ss + rs - Sa - ra) / ((Sa+ra)(Ss+rs))
    a = K * r * (dS + (rs - ra)) / ((Sa + ra) * (Ss + rs))
    # kappa: (1/2)(1/Sa - 1/Ss) = (1/2) dS / (Sa Ss)
    kap = K * 0.5 * dS / (Sa * Ss)
    # kappa': -(r/2)(1/Sa^3 - 1/Ss^3) = -(r/2)(Ss^3 - Sa^3)/(Sa^3 Ss^3)
    dkap = -K * 0.5 * r * dS * (Ss * Ss + Ss * Sa + Sa * Sa) / (Sa**3 * Ss**3)
    ga = 0.5 * r * r / (Sa * (Sa + ra) ** 2)
    gs = 0.5 * r * r / (Ss * (Ss + rs) ** 2)
    gam = K * (ga - gs)
    return a, kap, dkap, gam


_NFW_CACHE: dict = {}


def nfw_unit_parts(x):
    """Unit NFW (kappa_s = 1, rs = 1): a = 4 h(x)/x, kappa = 2 g(x), kappa' = 2 g'(x), gamma = 4h/x^2 - 2g.

    mpmath at 30 digits (g'(x) = [-(1 - x^2 f)/x - 2x(1 - f)] / (x^2 - 1)^2, f' = (1 - x^2 f)/(x (x^2 - 1)))."""
    import mpmath as mp

    mp.mp.dps = 30
    out = np.empty((4, len(x)))
    for k, xv in enumerate(np.asarray(x, float)):
        X = mp.mpf(xv)
        if abs(X - 1) < mp.mpf("1e-12"):
            X = X + mp.mpf("1e-12")
        if X < 1:
            f = mp.acosh(1 / X) / mp.sqrt(1 - X * X)
        else:
            f = mp.acos(1 / X) / mp.sqrt(X * X - 1)
        g = (1 - f) / (X * X - 1)
        h = mp.log(X / 2) + f
        dg = (-(1 - X * X * f) / X - 2 * X * (1 - f)) / (X * X - 1) ** 2
        a = 4 * h / X
        kap = 2 * g
        out[:, k] = [float(a), float(kap), float(2 * dg), float(a / X - kap)]
    return out


def nfw_unit_table_parts():
    if "parts" not in _NFW_CACHE:
        _NFW_CACHE["parts"] = nfw_unit_parts(X_GRID)
    return _NFW_CACHE["parts"]


# ----------------------------------------------------------------------------- radial tables
class RadialTable:
    """M, L, A on the unit log grid X_GRID and their monotone envelopes.

    x_sing: below this x the implemented deflection is not C^2 (singular centre or library
    guard); C2 and C1 bounds return inf there."""

    def __init__(self, a, kap, dkap, gam, x_sing=X_LO):
        x = X_GRID
        P = 2 * dkap + 2 * gam / x
        Q = -2 * gam / x
        self.M = m_from_pq(P, Q)
        self.L = np.maximum(np.abs(kap + gam), np.abs(kap - gam))
        self.A = np.abs(a)
        for name in ("M", "L", "A"):
            v = getattr(self, name)
            if not np.all(np.isfinite(v)):
                raise ValueError(f"non-finite {name} in radial table")
        self.M_up = np.maximum.accumulate(self.M[::-1])[::-1]
        self.L_up = np.maximum.accumulate(self.L[::-1])[::-1]
        self.A_up = np.maximum.accumulate(self.A[::-1])[::-1]
        self.A_dn = np.maximum.accumulate(self.A)
        lr = 0.0
        for v in (self.M, self.L, self.A):
            pos = v > 0
            w = np.log(np.where(pos, v, 1.0))
            dl = np.abs(np.diff(w))[(pos[1:] & pos[:-1])]
            lr = max(lr, float(dl.max()) if dl.size else 0.0)
        self.max_adjacent_log_ratio = lr
        self.safety = math.exp(2 * lr) * (1 + 1e-9)
        self.x_sing = float(x_sing)

    @staticmethod
    def _floor_idx(x):
        with np.errstate(divide="ignore", invalid="ignore"):
            k = np.floor(np.log(np.maximum(x, 1e-300) / X_LO) / _LOG_RHO)
        return np.clip(k, 0, _N - 1).astype(np.int64)

    @staticmethod
    def _ceil_idx(x):
        with np.errstate(divide="ignore", invalid="ignore"):
            k = np.ceil(np.log(np.maximum(x, 1e-300) / X_LO) / _LOG_RHO)
        return np.clip(k, 0, _N - 1).astype(np.int64)

    def m_up(self, x, pointwise=False):
        x = np.asarray(x, float)
        if pointwise:
            k = np.clip(np.rint(np.log(np.maximum(x, 1e-300) / X_LO) / _LOG_RHO), 0, _N - 1).astype(
                np.int64
            )
            v = self.M[k]
        else:
            v = self.M_up[self._floor_idx(x)] * self.safety
        return np.where(x < self.x_sing, np.inf, v)

    def l_up(self, x):
        x = np.asarray(x, float)
        return np.where(x < self.x_sing, np.inf, self.L_up[self._floor_idx(x)] * self.safety)

    def a_bound(self, xd, xD):
        xd = np.asarray(xd, float)
        xD = np.asarray(xD, float)
        up = self.A_up[self._floor_idx(xd)]
        dn = np.where(xD >= X_HI, self.A.max(), self.A_dn[self._ceil_idx(xD)])
        return np.minimum(up, dn) * self.safety


_TABLES: dict = {}


def dpie_unit_table(ratio):
    """Unit table (rs = 1, b0 = 1) for core ratio ra/rs."""
    key = ("dpie", float(ratio))
    if key not in _TABLES:
        if len(_TABLES) > 4000:
            _TABLES.clear()
        a, kap, dkap, gam = dpie_parts(X_GRID, float(ratio), 1.0, 1.0)
        _TABLES[key] = RadialTable(a, kap, dkap, gam, x_sing=X_LO)
    return _TABLES[key]


def nfw_unit_table():
    key = ("nfw",)
    if key not in _TABLES:
        a, kap, dkap, gam = nfw_unit_table_parts()
        _TABLES[key] = RadialTable(a, kap, dkap, gam, x_sing=1e-6)
    return _TABLES[key]


# ----------------------------------------------------------------------------- profile bounds
@dataclass
class ProfileBound:
    """Bounds for one mass profile, in its own (unscaled) deflection units."""

    cls: str
    family: str
    status: str  # "analytic" | "enveloped ..." | "none"
    centre: np.ndarray
    kind: str  # "sis" | "table" | "sie" | "shear" | "none"
    length: float = 1.0  # table length scale (x = r / length)
    amp: float = 1.0  # A = amp A_u, L = amp/length L_u, M = amp/length^2 M_u
    table: RadialTable | None = None
    C: dict = field(default_factory=dict)  # sie: C_M, C_L, C_A; sis: b
    r_sing: float = 0.0  # C2/C1 refused for d < r_sing (physical units)
    note: str = ""

    # --- envelopes (physical units) ---
    def M_env(self, d, pointwise=False):
        d = np.asarray(d, float)
        if self.kind == "shear":
            return np.zeros_like(d)
        if self.kind == "sis":
            with np.errstate(divide="ignore"):
                return np.where(d < self.r_sing, np.inf, (2 / math.sqrt(3)) * self.C["b"] / d**2)
        if self.kind == "sie":
            with np.errstate(divide="ignore"):
                return np.where(d < self.r_sing, np.inf, self.C["C_M"] / d**2)
        if self.kind == "table":
            return self.amp / self.length**2 * self.table.m_up(d / self.length, pointwise=pointwise)
        return np.full_like(d, np.inf)

    def L_env(self, d):
        d = np.asarray(d, float)
        if self.kind == "shear":
            return np.zeros_like(d)
        if self.kind == "sis":
            with np.errstate(divide="ignore"):
                return np.where(d < self.r_sing, np.inf, self.C["b"] / d)
        if self.kind == "sie":
            with np.errstate(divide="ignore"):
                return np.where(d < self.r_sing, np.inf, self.C["C_L"] / d)
        if self.kind == "table":
            return self.amp / self.length * self.table.l_up(d / self.length)
        return np.full_like(d, np.inf)

    def A_env(self, d, D):
        d = np.asarray(d, float)
        if self.kind == "shear":
            return np.full_like(d, np.inf)  # unbounded, but its e_p is exactly 0 (C2 = 0)
        if self.kind == "sis":
            return np.zeros_like(d) + self.C["b"]
        if self.kind == "sie":
            return np.zeros_like(d) + self.C["C_A"]
        if self.kind == "table":
            return self.amp * self.table.a_bound(
                d / self.length, np.asarray(D, float) / self.length
            )
        return np.full_like(d, np.inf)

    def eps(self, d, D, R, lmax, mode="full"):
        """Bound on |e_p| over a triangle with centre distance range [d, D], circumradius R, longest edge lmax.

        mode: "full" min(C2, C1, C0); "c2" C2 only (no osc term); "pointwise" full but M at r = d
        (no monotone envelope; ablation only, NOT a valid bound for cored profiles); "c2c0" min(C2, C0)
        (the brief's claim without the C1 term)."""
        if self.kind == "shear":
            return np.zeros_like(np.asarray(d, float))
        c2 = self.M_env(d, pointwise=(mode == "pointwise")) * (R * R / 2)
        if mode == "c2":
            return c2
        c0 = 2 * self.A_env(d, D)
        if mode == "c2c0":
            return np.minimum(c2, c0)
        c1 = self.L_env(d) * lmax
        return np.minimum(np.minimum(c2, c1), c0)

    def noise(self, r, repaired=False):
        """Bound on |alpha_implemented(x) - alpha_exact(x)| at distance r from the centre (fp64 + guards).

        The certified root set is that of the exact analytic model; every evaluated point carries
        this error. Derived from the library formulas with a x2-x4 margin (measured for NFW, see
        test_bounds.py):
          dPIE  N = sqrt(R^2+a^2) - a - sqrt(R^2+s^2) + s, |alpha| = K N / R:
                16 eps K (Sa + Ss) / R + 8 eps A
          SIS   8 eps b
          SIE   psi = sqrt(q^2 x^2 + y^2 + 1e-16): 2 C_A 1e-16 / (q^2 r^2) + 16 eps C_A
          NFW   x = r/rs >= 1e-6: amp 64 eps (|ln(x/2)| + 2) / min(x, 1) (h = ln(x/2) + f cancels);
                x < 1e-6: the library returns 0, error <= amp a_u(1e-6) (about 7e-4" for the haloes)
        Diverges as r -> 0 for dPIE / SIE: a vertex within ~1e-10" of such a centre is always kept.

        repaired=True: the caller re-evaluates every point where a dPIE / NFW library noise exceeds
        NOISE_CAP with the stable closed form (alpha_model; relative error a few eps), so the noise
        is capped at NOISE_CAP (solver_certified.repair_trace does this for every traced vertex)."""
        r = np.asarray(r, float)
        if repaired and self.kind == "table":
            return np.minimum(self.noise(r, repaired=False), NOISE_CAP)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            if self.kind == "shear":
                return np.zeros_like(r)
            if self.kind == "sis":
                return np.zeros_like(r) + 8 * EPS * self.C["b"]
            if self.kind == "sie":
                q = self.C.get("q") or 1.0
                return 2 * self.C["C_A"] * 1e-16 / (q * q * r * r) + 16 * EPS * self.C["C_A"]
            if self.kind == "table" and self.family == "dpie":
                ra, rs, b0 = self.C["ra"], self.C["rs"], self.C["b0"]
                K = b0 * rs / (rs - ra)
                Sa = np.sqrt(r * r + ra * ra)
                Ss = np.sqrt(r * r + rs * rs)
                return 16 * EPS * K * (Sa + Ss) / r + 8 * EPS * self.A_max
            if self.kind == "table" and self.family == "nfw":
                x = r / self.length
                main = (
                    self.amp
                    * 64
                    * EPS
                    * (np.abs(np.log(np.maximum(x, 1e-300) / 2)) + 2)
                    / np.minimum(np.maximum(x, 1e-6), 1.0)
                )
                return np.where(x < 1e-6, self.amp * self.C["a_u_cut"] * 1.01 + main, main)
        return np.full_like(r, np.inf)

    @property
    def A_max(self):
        """Global sup |alpha_p| (inf for external shear: it is handled through the field size)."""
        if self.kind == "sis":
            return self.C["b"]
        if self.kind == "sie":
            return self.C["C_A"]
        if self.kind == "table":
            return self.amp * float(self.table.A.max() * self.table.safety)
        return np.inf

    def osc(self, d, D, lmax):
        """The derivative-free part min(C1, C0)."""
        return np.minimum(self.L_env(d) * lmax, 2 * self.A_env(d, D))

    def alpha_model(self, pts):
        """This bound's own model of the deflection (y, x) at pts (consistency check)."""
        pts = np.asarray(pts, float).reshape(-1, 2)
        dv = pts - self.centre
        r = np.hypot(dv[:, 0], dv[:, 1])
        if self.kind == "sis":
            a = np.full_like(r, self.C["b"])
        elif self.kind == "table" and self.family == "dpie":
            a = dpie_parts(r, self.C["ra"], self.C["rs"], self.C["b0"])[0]
        elif self.kind == "table" and self.family == "nfw":
            a = self.amp * nfw_unit_parts(r / self.length)[0]
        else:
            raise NotImplementedError
        with np.errstate(all="ignore"):
            out = (a / r)[:, None] * dv
        regular = self.kind == "table" and (self.family == "nfw" or self.C.get("ra", 0.0) > 0)
        out[r == 0] = 0.0 if regular else np.nan
        return out


def _sie_constants(profile, b_scale):
    """Angular sup of |D^2 alpha|_u r^2, ||D alpha|| r and |alpha| for a degree-0 homogeneous deflection."""
    import autolens as al

    c = np.asarray(profile.centre, float)
    r0 = float(b_scale)
    h = 1e-3 * r0
    phis = np.linspace(0, 2 * np.pi, 7200, endpoint=False)
    base = c + r0 * np.stack([np.sin(phis), np.cos(phis)], axis=1)
    dirs = np.array(
        [
            [1.0, 0.0],
            [math.sin(math.pi / 3), math.cos(math.pi / 3)],
            [math.sin(2 * math.pi / 3), math.cos(2 * math.pi / 3)],
        ]
    )  # (y, x) unit vectors

    def defl(p):
        return np.asarray(profile.deflections_yx_2d_from(grid=al.Grid2DIrregular(p)), float)

    a0 = defl(base)
    second = []
    for u in dirs:
        st = [defl(base + k * h * u) for k in (-2, -1, 1, 2)]
        second.append((-st[0] + 16 * st[1] - 30 * a0 + 16 * st[2] - st[3]) / (12 * h * h))
    # second[k] = T[u_k, u_k] = Tyy uy^2 + 2 Tyx uy ux + Txx ux^2  ->  solve for Tyy, Tyx, Txx
    Amat = np.array([[u[0] ** 2, 2 * u[0] * u[1], u[1] ** 2] for u in dirs])
    Ainv = np.linalg.inv(Amat)
    S = np.stack(second, axis=0)  # (3, N, 2)
    T = np.einsum("ij,jnk->ink", Ainv, S)  # Tyy, Tyx, Txx
    psis = np.linspace(0, np.pi, 1440, endpoint=False)
    uy, ux = np.sin(psis), np.cos(psis)
    best = np.zeros(len(phis))
    for k in range(len(psis)):
        v = T[0] * uy[k] ** 2 + 2 * T[1] * uy[k] * ux[k] + T[2] * ux[k] ** 2
        best = np.maximum(best, np.hypot(v[:, 0], v[:, 1]))
    # first derivatives (4th order)
    J = []
    for u in (np.array([1.0, 0.0]), np.array([0.0, 1.0])):
        st = [defl(base + k * h * u) for k in (-2, -1, 1, 2)]
        J.append((st[0] - 8 * st[1] + 8 * st[2] - st[3]) / (12 * h))
    Jm = np.stack(J, axis=-1)  # (N, 2 comps, 2 dirs)
    Lnorm = np.linalg.norm(Jm, ord=2, axis=(1, 2))
    return {
        "C_M": float(best.max() * r0**2 * SIE_SAFETY),
        "C_L": float(Lnorm.max() * r0 * SIE_SAFETY),
        "C_A": float(np.hypot(a0[:, 0], a0[:, 1]).max() * SIE_SAFETY),
        "C_M_min_over_angle": float(best.min() * r0**2),
        "C_Amin": float(np.hypot(a0[:, 0], a0[:, 1]).min() / SIE_SAFETY),
    }


_SIE_CACHE: dict = {}


def bound_for_profile(profile, check=True) -> ProfileBound:
    """ProfileBound for a PyAutoGalaxy mass-profile object (status "none" if no bound is derived)."""
    name = type(profile).__name__
    centre = np.asarray(getattr(profile, "centre", (0.0, 0.0)), float)
    status = STATUS.get(name, "none")
    if name == "ExternalShear":
        return ProfileBound(name, "shear", status, centre, "shear")
    if name == "IsothermalSph":
        b = float(profile.einstein_radius)
        pb = ProfileBound(name, "sis", status, centre, "sis", C={"b": b}, r_sing=1e-6 * b)
    elif name in ("dPIEMassB0Sph", "dPIEMassSph"):
        ra, rs, b0 = float(profile.ra), float(profile.rs), float(profile.b0)
        if not (0 <= ra < rs and b0 > 0):
            return ProfileBound(
                name, "dpie", "none", centre, "none", note=f"ra={ra} rs={rs} b0={b0}"
            )
        tab = dpie_unit_table(ra / rs)
        pb = ProfileBound(
            name,
            "dpie",
            status,
            centre,
            "table",
            length=rs,
            amp=b0,
            table=tab,
            C={"ra": ra, "rs": rs, "b0": b0},
            r_sing=X_LO * rs,
        )
    elif (
        name in ("NFWSph", "NFWMCRLudlowSph")
        and abs(float(getattr(profile, "inner_slope", 1.0)) - 1.0) < 1e-12
    ):
        ks, rs = float(profile.kappa_s), float(profile.scale_radius)
        pb = ProfileBound(
            name,
            "nfw",
            status,
            centre,
            "table",
            length=rs,
            amp=ks * rs,
            table=nfw_unit_table(),
            C={"kappa_s": ks, "rs": rs, "a_u_cut": float(nfw_unit_parts(np.array([1e-6]))[0, 0])},
            r_sing=1e-6 * rs,
        )
    elif name == "Isothermal":
        q = float(profile.axis_ratio()) if callable(getattr(profile, "axis_ratio", None)) else None
        b = float(profile.einstein_radius)
        key = (tuple(float(v) for v in profile.ell_comps), b)
        if key not in _SIE_CACHE:
            _SIE_CACHE[key] = _sie_constants(profile, b)
        C = dict(_SIE_CACHE[key])
        C["q"] = q
        pb = ProfileBound(name, "sie", status, centre, "sie", C=C, r_sing=1e-6 * b)
    else:
        return ProfileBound(
            name, "unknown", "none", centre, "none", note="no derived bound for this class"
        )
    if check:
        ok, msg = consistency_check(pb, profile)
        if not ok:
            return ProfileBound(
                name, pb.family, "none", centre, "none", note="consistency check failed: " + msg
            )
    return pb


def consistency_check(pb: ProfileBound, profile, rtol=1e-8):
    """The bound's deflection model must equal the implemented deflection (the bound is for that code)."""
    import autolens as al

    rng = np.random.default_rng(12345)
    if pb.kind == "sie":
        u = rng.normal(size=(5, 2))
        u /= np.hypot(u[:, 0], u[:, 1])[:, None]
        p1 = pb.centre + 0.7 * pb.C["C_A"] * u
        p2 = pb.centre + 3.1 * 0.7 * pb.C["C_A"] * u
        a1 = np.asarray(profile.deflections_yx_2d_from(grid=al.Grid2DIrregular(p1)))
        a2 = np.asarray(profile.deflections_yx_2d_from(grid=al.Grid2DIrregular(p2)))
        err = float(np.abs(a1 - a2).max() / np.abs(a1).max())
        return err < 1e-10, f"SIE not homogeneous of degree 0 (rel {err:.2e})"
    scale = pb.length if pb.kind == "table" else pb.C["b"]
    radii = scale * np.array([1e-3, 0.03, 0.3, 1.0, 3.0, 30.0])
    ang = rng.uniform(0, 2 * np.pi, len(radii))
    pts = pb.centre + radii[:, None] * np.stack([np.sin(ang), np.cos(ang)], axis=1)
    lib = np.asarray(profile.deflections_yx_2d_from(grid=al.Grid2DIrregular(pts)), float)
    mod = pb.alpha_model(pts)
    err = float(np.max(np.hypot(*(lib - mod).T) / np.maximum(np.hypot(*lib.T), 1e-300)))
    return err < rtol, f"model vs library deflection rel err {err:.2e}"


# ----------------------------------------------------------------------------- lens-level helpers
def mass_profiles(lensmap):
    """[(profile object, redshift)] for every mass profile in front of the lens map's source plane."""
    import autogalaxy as ag

    out = []
    for g in lensmap.raw_tracer.galaxies:
        if float(g.redshift) >= lensmap.source_redshift:
            continue
        for p in g.cls_list_from(cls=ag.mp.MassProfile):
            out.append((p, float(g.redshift)))
    return out


def distance_ratio(lensmap, profiles):
    """r_j with beta = theta - r_j sum_p alpha_p, measured at 3 probe points (raw tracer, uncounted)."""
    import autolens as al

    probe = np.array([[3.1234, 2.7111], [-5.3321, 7.9012], [0.5113, -1.3127]])
    g = al.Grid2DIrregular(probe)
    tot = sum(np.asarray(p.deflections_yx_2d_from(grid=g), float) for p, _ in profiles)
    tr = np.asarray(
        lensmap.raw_tracer.deflections_between_planes_from(
            grid=g, plane_i=0, plane_j=lensmap.plane_index
        ),
        float,
    )
    ratio = tr / tot
    r0 = float(np.median(ratio))
    ok = bool(np.allclose(ratio, r0, rtol=1e-9, atol=0))
    return r0, ok, ratio


def lens_bounds(lensmap):
    """Bounds for every profile of a lens map, its distance ratio and refusal flags.

    Returns dict(bounds=[ProfileBound], ratio, flags={no_bound, multi_plane, ratio_inconsistent}, ...)."""
    profs = mass_profiles(lensmap)
    zs = sorted({z for _, z in profs})
    flags = {"multi_plane": len(zs) > 1, "no_bound": False, "ratio_inconsistent": False}
    bounds = [bound_for_profile(p) for p, _ in profs]
    missing = [(b.cls, b.note) for b in bounds if b.status == "none"]
    flags["no_bound"] = bool(missing)
    ratio, ok, _ = distance_ratio(lensmap, profs) if profs else (1.0, True, None)
    flags["ratio_inconsistent"] = not ok
    return {
        "bounds": bounds,
        "profiles": [p for p, _ in profs],
        "ratio": ratio,
        "flags": flags,
        "lens_redshifts": zs,
        "missing": missing,
        "families": sorted({(b.cls, b.status) for b in bounds}),
    }


def profile_status_table():
    return dict(STATUS)
