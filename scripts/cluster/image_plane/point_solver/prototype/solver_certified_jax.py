# RESEARCH PROTOTYPE (point_solver_robust, 2026-11-28 to 2026-12-03), not library code: kept because it is the
# code the evidence in results/cluster/image_plane/point_solver/ was produced with. The library version is
# al.CertifiedPointSolver (PyAutoLens#909). See scripts/cluster/image_plane/point_solver/README.md.
"""Certified image finder in JAX with static shapes (prototype of scripts/solver_certified.py).

    cj = CertifiedJax(field, scale=2.0, s_stop=0.001, K=512, backend="B", bound_mode="jax")
    model = cj.model_from_lensmap(lensmap)          # pytree: tracer (backend A) or stacked params (B)
    src = cj.sources([lm1, lm2, ...], betas)        # per-source beta, distance ratio r_j
    out = cj.solve(model, src)                      # jit; vmap over the S sources of the model

One massive lens plane: beta_j(theta) = theta - r_j sum_p alpha_p(theta), r_j the distance ratio of
source plane j (measured with bounds.distance_ratio, it does not depend on the mass parameters, so it
is an input, not a model parameter).

Algorithm (static shapes throughout)
------------------------------------
Level 0  The library's step-0 triangle lattice over the field (static constant). Its unique vertices
         are deflected ONCE per model and eps_T is computed for every lattice triangle ONCE per model
         (unscaled: E0 = sum_p [eps_p + noise_p]); per source eps_T = r_j E0 + delta_fp_j.
Per source  keep = (traced triangle non-finite) | dist(beta_s, traced triangle) <= eps_T. The kept
         triangles are compacted into K static slots with lax.top_k on the score dist / eps_T (non-finite
         first). If more than K pass, the K with the smallest score are kept and ``overflow`` is set:
         never a silent truncation.
Levels 1..n-1 (lax.scan, identical shapes): every slot is split into 4 children; the 3 edge midpoints
         per parent are deflected (3K points, no lattice bookkeeping, shared midpoints are traced twice);
         eps for the 4K children; keep; compact 4K -> K; overflow accumulates. The scan stops when the
         side is <= s_stop (n_levels = ceil(log2(scale / s_stop)) + 1, as the NumPy solver).
Finish   A fixed-iteration damped Newton (lax.fori_loop, Jacobian by jax.jacfwd, step length clipped to
         2 max(s_stop, 1e-4)) from each valid final cell's centroid. Accepted when |F| < 1e-8" and the
         Newton correction at the final point is < 1e-7", and the root lies within 2 cell sides of the
         centroid. De-duplicated at 1e-6" with a K x K mask; |mu| > mu_threshold last. A valid final
         cell whose Newton did not converge, or converged further than 2 sides away, counts in
         ``n_unresolved``. Returns padded images with a validity mask and flags.
Gradient The search and Newton run on stop_gradient(model). The returned position is
         x* - J(x*)^-1 F(x*; model) with x* and J stop-gradiented: its value is one more Newton step and
         its derivative is exactly the implicit-function derivative -J^-1 dF/dp (no unrolled Newton).

Bounds (per profile, vectorised over profiles, valid for parameters that change every call)
------------------------------------------------------------------------------------------
eps_p = min(C2, C1, C0) with the monotone envelopes of bounds.py; eps_T = r_j sum_p (eps_p + noise_p)
+ delta_fp. Two modes:

bound_mode="jax" (the default; no per-model table, parameters may be traced):
  IsothermalSph   closed form (bounds.py ANALYTIC): M = (2/sqrt3) b/d^2, L = b/d, A = b.
  ExternalShear   eps = 0 (alpha linear).
  NFWSph / NFWMCRLudlowSph (inner slope 1)
                  bounds.py's universal table in x = r/rs (static constant, the same numbers), looked up
                  by arithmetic floor / ceil index on the log grid.
  dPIE, ra == 0   bounds.py's zero-core table, universal in x = r/rs (static constant, same numbers).
  dPIE, ra > 0    alpha = K [PIE(ra) - PIE(rs)], K = b0 rs / (rs - ra), so by the triangle inequality
                  e_dPIE <= K (e_PIE(ra) + e_PIE(rs)), each cored-isothermal term bounded in CLOSED FORM:
                  a(r; c) = r / (S + c) increases with r  -> A over [d, D] = a(D);
                  L = kbar = 1 / (S + c) decreases        -> L_up(d) = 1 / (S(d) + c);
                  M(x = r/c) = M_u(x) / c^2 is unimodal with its peak at x* (universal constants x*,
                  M_u(x*) found on a dense grid with a safety factor) -> M_up(d) = M_u(max(d/c, x*)) / c^2.
                  Looser than bounds.py's per-ratio table (the cancellation of the two terms beyond rs is
                  lost); measured in test_bounds_jax.py.
  Isothermal (SIE) radial dependence analytic (M = C_M/r^2, L = C_L/r, A = C_A); the angular constants
                  per unit Einstein radius are a static table in the axis ratio q (log-spaced nodes, 0.02
                  to 1), computed from the backend-B SIE with EXACT autodiff derivatives (no finite
                  differences) at 1801 angles per quadrant x 720 directions; conservative on each q
                  interval: max of the two nodes x exp(|log ratio|) x 1.01. q < 0.02 gives inf (every
                  triangle kept, the overflow flag is raised).
bound_mode="np": bounds.py's numbers exactly (per-profile cored-dPIE tables and per-profile SIE
  constants computed in NumPy by bounds.py and passed as arrays). For the kept-set comparison only: the
  arrays must be recomputed outside jit when the parameters change.

Noise terms (|alpha_implemented - alpha_exact|, bounds.ProfileBound.noise formulas, ported):
  backend A (library deflections, NOT repaired): the uncapped bounds.py formulas (dPIE cancellation
    16 eps K (Sa+Ss)/r + 8 eps A_max, SIS 8 eps b, SIE 2 C_A 1e-16/(q^2 r^2) + 16 eps C_A, NFW
    64 eps amp (|ln(x/2)| + 2)/min(x, 1) and the zero-guard jump amp a_u(1e-6) for x < 1e-6). The NumPy
    solver instead re-traces noisy points with a stable closed form (repair_trace); here a vertex next
    to a dPIE / NFW centre simply carries the larger noise and its triangle tends to be kept.
  backend B (project-local stable formulas: cancellation-free dPIE, NFW without a zero guard and with a
    cancellation-free h(x) for x < 0.5): the same formulas capped at NOISE_CAP = 1e-9 for dPIE / NFW,
    exactly as bounds.py's "repaired" noise (the B formulas are what repair_trace evaluates).
  The noise is evaluated at rv = | |c - g| - R | (a lower bound on the vertex distances), replaced by the
  exact minimum vertex distance when rv < 1e-6" (as solver_certified.py); for NFW (whose noise grows
  slowly for x > 2) the max with the noise at D is taken.
  delta_fp = 4 eps (P + 4)(2 half + r_j sum_p A_max_p + 1), as solver_certified.py, with the shear term
  2 half max(|gamma|, hypot(0.1, 0.1)).

Deflection backends
-------------------
A  the library: tracer.deflections_between_planes_from(Grid2DIrregular(x), xp=jnp, plane_j=ref) / r_ref,
   tracer passed as a pytree argument (autolens.jax.register_tracer_classes); one Python call per
   profile per call site.
B  project-local stacked kernels, one per family (SIS, SIE, dPIE (B0Sph / Sph), NFW, shear), parameters
   stacked per family. Checked against the library to ~1e-10" away from centres (test_bounds_jax.py).

Contract: one massive lens plane, fp64, the field's step-0 lattice, the families above.
"""

from __future__ import annotations

import sys as _sys  # noqa: E402  (autolens_profiling: the harness folder holds _paths.py)

_sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import _paths  # noqa: E402,F401  (harness, prototype/ and _oracle on sys.path)

import math
from functools import partial
from pathlib import Path

import numpy as np

import jax
import jax.numpy as jnp
from jax import lax

jax.config.update("jax_enable_x64", True)

import bounds as B  # noqa: E402

EPS = B.EPS
SQRT3 = math.sqrt(3.0)
X_LO, X_HI, RHO = B.X_LO, B.X_HI, B.RHO
LOG_RHO = math.log(RHO)
N_X = int(B._N)
NOISE_CAP = B.NOISE_CAP
DEDUP = 1e-6
RES_TOL = 1e-8
STEP_TOL = 1e-7
SIE_Q_MIN = 0.02
SIE_TABLE_SAFETY = 1.01
PIE_SAFETY = 1.0 + 1e-9
HERE = Path(__file__).resolve().parent
TABLE_FILE = __import__("_paths").RESULTS / "certified_jax_tables.npz"

# Phase 4 (2026-11-29): the workarounds for the OLD PyAutoGalaxy centre behaviour (before #769/#771/#774/#775) are
# off by default. CENTRE_WORKAROUNDS = True restores the phase-3 behaviour exactly (SIE 1e-16 regulariser in the
# backend-B deflection and its noise term, NaN deflection at an SIS / zero-core dPIE centre with the on-centre branch
# of the cut test, NFW zero-guard jump + near-centre growth noise, dPIE 1/r cancellation noise, the exact-minimum-
# vertex-distance replacement below 1e-6", and the uncapped-vs-capped noise split between backends A and B).
# It is read at TRACE time: CertifiedJax(centre_workarounds=...) sets it at the start of every trace of its solve.
CENTRE_WORKAROUNDS = False


def set_centre_workarounds(flag):
    global CENTRE_WORKAROUNDS
    CENTRE_WORKAROUNDS = bool(flag)


FAMILY_OF = {
    "IsothermalSph": "sis",
    "Isothermal": "sie",
    "dPIEMassB0Sph": "dpie",
    "dPIEMassSph": "dpie",
    "NFWSph": "nfw",
    "NFWMCRLudlowSph": "nfw",
    "ExternalShear": "shear",
}
FAMILIES = ("sis", "sie", "dpie", "nfw", "shear")

# 2026-11-30 (elliptical families, scripts/pie_elliptical.py): an ELLIPTICAL dPIE (dPIEMass, dPIEMassB0) is stacked as
# two pieces, zero-core -> "sie" (b = b0) + "pie" (core rs, amp -b0); cored -> "pie" (ra, +K) + "pie" (rs, -K),
# K = b0 rs / (rs - ra). Family "pie" = the cored isothermal ellipsoid with a signed amplitude. Models without these
# classes get no "pie" entry at all, so their pytrees, bounds and results are unchanged. Backend B only.
EDPIE_CLASSES = ("dPIEMass", "dPIEMassB0")
FAMILY_OF.update({n: "edpie" for n in EDPIE_CLASSES})
# 2026-12-02 (phase 8): ELLIPTICAL NFW (al.mp.NFW and the elliptical mass-concentration classes; "NFWStable" is
# nfw_elliptical_bounds' stable-kernel copy) -> family "nfwe": stacked {c, q, phi, ks, rs}; deflection
# nfw_elliptical_jac.nfw_defl_j (the stable kernel's values with the accurate Jacobian under jax.jacfwd), bounds
# nfw_elliptical_bounds.NfweBounds (results/elliptical_nfw_summary.md). Backend B only. Models without these classes
# get no "nfwe" entry, so their pytrees, bounds and results are unchanged.
NFWE_CLASSES = ("NFW", "NFWMCRLudlow", "NFWMCRScatterLudlow", "NFWStable")
FAMILY_OF.update({n: "nfwe" for n in NFWE_CLASSES})
# phase 8 task 8: spherical NFW classes that are the spherical family under another parameterisation (kappa_s and
# scale_radius are set by the class): adapters only (test_nfw_adapters.py checks the stacked parameters to 1e-12")
NFW_SPH_ADAPTERS = ("NFWMCRDuffySph", "NFWVirialMassConcSph", "NFWMCRScatterLudlowSph")
FAMILY_OF.update({n: "nfw" for n in NFW_SPH_ADAPTERS})


# ============================================================================ deflections, backend B
def _nfw_h(x):
    """NFW h(x) = ln(x/2) + f(x), stable for all x > 0 (x < 0.5: cancellation-free form)."""
    u = 1.0 - x * x
    # (a) small x: h = ln(2/x) x^2/((1+s)s) + log1p(-x^2/(2(1+s)))/s, s = sqrt(1-x^2)
    xa = jnp.clip(x, 1e-300, 0.5)
    s = jnp.sqrt(1.0 - xa * xa)
    h_small = (
        jnp.log(2.0 / xa) * xa * xa / ((1.0 + s) * s) + jnp.log1p(-xa * xa / (2.0 * (1.0 + s))) / s
    )
    # (b) near x = 1: f = 1 + u g(u), g = sum u^k / (2k + 3)
    un = jnp.clip(u, -0.1, 0.1)
    g = 1.0 / (2.0 * 24 + 3.0)
    for k in range(23, -1, -1):
        g = g * un + 1.0 / (2.0 * k + 3.0)
    xn = jnp.clip(x, 0.9, 1.1)
    h_near = jnp.log(xn / 2.0) + 1.0 + un * g
    # (c) x in [0.5, 1) outside the window: arccosh(1/x)/sqrt(1-x^2)
    xl = jnp.clip(x, 0.5, 0.999)
    h_lo = jnp.log(xl / 2.0) + jnp.arccosh(1.0 / xl) / jnp.sqrt(1.0 - xl * xl)
    # (d) x > 1 outside the window: arccos(1/x)/sqrt(x^2-1)
    xg = jnp.maximum(x, 1.001)
    h_hi = jnp.log(xg / 2.0) + jnp.arccos(1.0 / xg) / jnp.sqrt(xg * xg - 1.0)
    near = jnp.abs(u) < 0.1
    return jnp.where(x < 0.5, h_small, jnp.where(near, h_near, jnp.where(x < 1.0, h_lo, h_hi)))


def _sie_frame(dy, dx, q, b):
    """Library Isothermal deflection in the profile frame (alpha_y', alpha_x'); b = einstein_radius."""
    one_minus_q2 = 1.0 - q * q
    small = one_minus_q2 < 1.0e-4
    s = jnp.sqrt(jnp.where(small, 1.0, one_minus_q2))
    b_resc = b / (1.0 + q)  # einstein_radius_rescaled: (3-slope)/(1+q) * b (verified vs library)
    factor = 2.0 * b_resc * q / s
    if CENTRE_WORKAROUNDS:
        psi = jnp.sqrt(
            q * q * dx * dx + dy * dy + 1e-16
        )  # phase 1-3: the old library's regulariser
        is_c = jnp.zeros(jnp.broadcast_shapes(jnp.shape(dx), jnp.shape(dy), jnp.shape(q)), bool)
    else:
        # phase 4: as PyAutoGalaxy bf4d9552 (#769): no softening; exactly 0 at the centre (double-where, finite gradient)
        psi2 = q * q * dx * dx + dy * dy
        is_c = psi2 == 0.0
        psi = jnp.sqrt(jnp.where(is_c, 1.0, psi2))
    ay = factor * jnp.arctanh(
        jnp.where(small, 0.0, s * dy / psi)
    )  # double-where: no NaN derivative at q = 1
    ax = factor * jnp.arctan(jnp.where(small, 0.0, s * dx / psi))
    ty, tx = dy / psi, dx / psi
    uy, ux = one_minus_q2 * ty * ty, -one_minus_q2 * tx * tx
    sy = ty * (1.0 + uy * (1.0 / 3.0 + uy * (1.0 / 5.0 + uy / 7.0)))
    sx = tx * (1.0 + ux * (1.0 / 3.0 + ux * (1.0 / 5.0 + ux / 7.0)))
    f2 = 2.0 * b_resc * q
    return (
        jnp.where(is_c, 0.0, jnp.where(small, f2 * sy, ay)),
        jnp.where(is_c, 0.0, jnp.where(small, f2 * sx, ax)),
    )


def defl_B_parts(params, X):
    """Per-family contributions: dict family -> (n_f, N, 2) (shear: (1, N, 2)), profile units."""
    X = jnp.asarray(X)
    out = {}
    y, x = X[None, :, 0], X[None, :, 1]
    p = params.get("sis")
    if p is not None and p["b"].shape[0]:
        dy, dx = y - p["c"][:, None, 0], x - p["c"][:, None, 1]
        if CENTRE_WORKAROUNDS:
            f = p["b"][:, None] / jnp.sqrt(dy * dy + dx * dx)  # NaN at the centre (old library)
        else:
            r2 = dy * dy + dx * dx  # phase 4: 0 at the centre, as bf4d9552
            is_c = r2 == 0.0
            f = jnp.where(is_c, 0.0, p["b"][:, None] / jnp.sqrt(jnp.where(is_c, 1.0, r2)))
        out["sis"] = jnp.stack([f * dy, f * dx], -1)
    p = params.get("sie")
    if p is not None and p["b"].shape[0]:
        dy, dx = y - p["c"][:, None, 0], x - p["c"][:, None, 1]
        ph = jnp.deg2rad(p["phi"])[:, None]
        cs, sn = jnp.cos(ph), jnp.sin(ph)
        xr = cs * dx + sn * dy
        yr = -sn * dx + cs * dy
        ay, ax = _sie_frame(yr, xr, p["q"][:, None], p["b"][:, None])
        out["sie"] = jnp.stack([sn * ax + cs * ay, cs * ax - sn * ay], -1)
    p = params.get("dpie")
    if p is not None and p["b0"].shape[0]:
        dy, dx = y - p["c"][:, None, 0], x - p["c"][:, None, 1]
        ra, rs, b0 = p["ra"][:, None], p["rs"][:, None], p["b0"][:, None]
        r2 = dy * dy + dx * dx
        is_c = jnp.zeros(r2.shape, bool) if CENTRE_WORKAROUNDS else (r2 + ra * ra) == 0.0
        r2s = jnp.where(is_c, 1.0, r2)  # phase 4: double-where, 0 at a zero-core centre
        Sa, Ss = jnp.sqrt(r2s + ra * ra), jnp.sqrt(r2s + rs * rs)
        dS = (rs * rs - ra * ra) / (Ss + Sa)
        K = b0 * rs / (rs - ra)
        f = (
            K * (dS + (rs - ra)) / ((Sa + ra) * (Ss + rs))
        )  # a / r; legacy: 0/0 at a zero-core centre (NaN)
        f = jnp.where(is_c, 0.0, f)
        out["dpie"] = jnp.stack([f * dy, f * dx], -1)
    p = params.get("nfw")
    if p is not None and p["ks"].shape[0]:
        dy, dx = y - p["c"][:, None, 0], x - p["c"][:, None, 1]
        rs, ks = p["rs"][:, None], p["ks"][:, None]
        r = jnp.sqrt(dy * dy + dx * dx)
        xx = r / rs
        xs = jnp.maximum(xx, 1e-150)
        f = jnp.where(
            xx > 0, 4.0 * ks * _nfw_h(xs) / (xs * xs), 0.0
        )  # a / r = 4 ks h / x^2 (regular at 0)
        out["nfw"] = jnp.stack([f * dy, f * dx], -1)
    p = params.get("pie")  # 2026-11-30: elliptical dPIE pieces
    if p is not None and p["amp"].shape[0]:
        import pie_elliptical as PE

        out["pie"] = PE.pie_defl(p["c"], p["q"], p["phi"], p["core"], p["amp"], X)
    p = params.get("nfwe")  # phase 8: elliptical NFW (accurate jacfwd)
    if p is not None and p["ks"].shape[0]:
        import nfw_elliptical_jac as NJ

        out["nfwe"] = NJ.nfw_defl_j(p["c"], p["q"], p["phi"], p["ks"], p["rs"], X)
    p = params.get("shear")
    if p is not None and p["g1"].shape[0]:
        g1, g2 = jnp.sum(p["g1"]), jnp.sum(p["g2"])
        ay = g2 * X[:, 1] - g1 * X[:, 0]
        ax = g1 * X[:, 1] + g2 * X[:, 0]
        out["shear"] = jnp.stack([ay, ax], -1)[None]
    return out


def defl_B(params, X):
    """sum_p alpha_p (profile units) at X (N,2), (y, x). Stacked kernels, one per family."""
    X = jnp.asarray(X)
    out = jnp.zeros_like(X)
    for fam, v in defl_B_parts(params, X).items():
        out = out + v.sum(0)
    return out


# ============================================================================ parameters
def mass_profiles_of(tracer, z_max):
    """[(profile, class name)] for every mass profile of galaxies in front of z_max (works on traced pytrees)."""
    import autogalaxy as ag

    out = []
    for g in tracer.galaxies:
        if float(g.redshift) >= z_max:
            continue
        for p in g.cls_list_from(cls=ag.mp.MassProfile):
            out.append(p)
    return out


def structure_of(profiles):
    """Static structure: per-family counts and the class order (refusal if a class has no bound)."""
    names = [type(p).__name__ for p in profiles]
    bad = [n for n in names if n not in FAMILY_OF]
    for p in profiles:
        if (
            type(p).__name__ in ("NFWSph", "NFWMCRLudlowSph") + NFW_SPH_ADAPTERS
            and abs(float(getattr(p, "inner_slope", 1.0)) - 1.0) > 1e-12
        ):
            bad.append(type(p).__name__ + "(inner_slope != 1)")
    counts = {f: sum(1 for n in names if FAMILY_OF.get(n) == f) for f in FAMILIES}
    ed = [p for p in profiles if type(p).__name__ in EDPIE_CLASSES]
    if ed:  # 2026-11-30: count the stacked pieces
        import pie_elliptical as PE

        n_pie = 0
        for p in ed:
            try:
                for pc in PE.pieces_of(p):
                    if pc["family"] == "sie":
                        counts["sie"] += 1
                    else:
                        n_pie += 1
                        if (
                            PE.NOISE_FACTOR * EPS * abs(pc["amp"]) * 3.0 > NOISE_CAP
                        ):  # finish's point noise assumes <= NOISE_CAP
                            bad.append(
                                type(p).__name__ + "(amplitude too large for the point-noise cap)"
                            )
                if PE.ellip_q_phi(p.ell_comps)[1] < PE.Q_MIN:
                    bad.append(type(p).__name__ + f"(q < {PE.Q_MIN})")
            except (ValueError, TypeError) as exc:
                bad.append(type(p).__name__ + f"({exc})")
        counts["pie"] = n_pie
    nf = [p for p in profiles if type(p).__name__ in NFWE_CLASSES]
    if nf:  # phase 8: elliptical NFW; q, kappa_s, r_s ranges are
        import nfw_elliptical as NE  # refused by the TRACED domain_ok, not here
        import nfw_elliptical_bounds as NB

        for p in nf:
            try:
                pc = NE.params_of(p)
                if NB.NOISE_FACTOR * EPS * abs(pc["ks"]) * abs(pc["rs"]) * 2.0 > NOISE_CAP:
                    bad.append(type(p).__name__ + "(amplitude too large for the point-noise cap)")
            except (ValueError, TypeError) as exc:
                bad.append(type(p).__name__ + f"({exc})")
        counts["nfwe"] = len(nf)
    return {"counts": counts, "names": tuple(names), "refuse": bad}


def params_from_profiles(profiles, xp=jnp):
    """Stacked per-family parameters from profile objects (attributes may be JAX tracers)."""
    import autogalaxy.convert as conv

    fam = {f: [] for f in FAMILIES + ("edpie", "nfwe")}
    for p in profiles:
        fam[FAMILY_OF[type(p).__name__]].append(p)
    a = lambda v: xp.asarray(v, dtype=xp.float64)
    c = lambda ps: (
        xp.stack([xp.stack([a(q.centre[0]), a(q.centre[1])]) for q in ps])
        if ps
        else xp.zeros((0, 2))
    )
    st = lambda vals: xp.stack([a(v) for v in vals]) if vals else xp.zeros((0,))
    # 2026-11-30: elliptical dPIEs -> pieces (concrete parameters only, backend B); none for every older model
    sie_x, pie_x, pair = [], [], []
    if fam["edpie"]:
        import pie_elliptical as PE

        for q in fam["edpie"]:
            pcs = PE.pieces_of(q)
            if len(pcs) == 2 and all(
                pc["family"] == "pie" for pc in pcs
            ):  # phase 6: a cored pair (+K, -K), partners
                assert pcs[0]["amp"] == -pcs[1]["amp"]
                k0 = len(pie_x)
                pair += [k0 + 1, k0]
            else:
                pair += [-1 for pc in pcs if pc["family"] == "pie"]
            for pc in pcs:
                (sie_x if pc["family"] == "sie" else pie_x).append(pc)
    out = {}
    out["sis"] = {"c": c(fam["sis"]), "b": st([q.einstein_radius for q in fam["sis"]])}
    qs, phis = [], []
    for q in fam["sie"]:
        qq, ang = conv.axis_ratio_and_angle_from(
            ell_comps=(a(q.ell_comps[0]), a(q.ell_comps[1])), xp=xp
        )
        qs.append(qq)
        phis.append(ang)
    if not sie_x:
        out["sie"] = {
            "c": c(fam["sie"]),
            "b": st([q.einstein_radius for q in fam["sie"]]),
            "q": st(qs),
            "phi": st(phis),
        }
    else:
        cc = [xp.stack([a(q.centre[0]), a(q.centre[1])]) for q in fam["sie"]] + [
            xp.stack([a(pc["c"][0]), a(pc["c"][1])]) for pc in sie_x
        ]
        out["sie"] = {
            "c": xp.stack(cc),
            "b": st([q.einstein_radius for q in fam["sie"]] + [pc["b"] for pc in sie_x]),
            "q": st(qs + [pc["q"] for pc in sie_x]),
            "phi": st(phis + [pc["phi"] for pc in sie_x]),
        }
    if pie_x:
        out["pie"] = {
            "c": xp.stack([xp.stack([a(pc["c"][0]), a(pc["c"][1])]) for pc in pie_x]),
            "q": st([pc["q"] for pc in pie_x]),
            "phi": st([pc["phi"] for pc in pie_x]),
            "core": st([pc["core"] for pc in pie_x]),
            "amp": st([pc["amp"] for pc in pie_x]),
            "pair": xp.asarray(np.array(pair, dtype=np.int32)),
        }
    out["dpie"] = {
        "c": c(fam["dpie"]),
        "ra": st([q.ra for q in fam["dpie"]]),
        "rs": st([q.rs for q in fam["dpie"]]),
        "b0": st([q.b0 for q in fam["dpie"]]),
    }
    out["nfw"] = {
        "c": c(fam["nfw"]),
        "ks": st([q.kappa_s for q in fam["nfw"]]),
        "rs": st([q.scale_radius for q in fam["nfw"]]),
    }
    out["shear"] = {
        "g1": st([q.gamma_1 for q in fam["shear"]]),
        "g2": st([q.gamma_2 for q in fam["shear"]]),
    }
    if fam["nfwe"]:  # phase 8 (concrete parameters, as the pie pieces)
        import nfw_elliptical as NE

        pcs = [NE.params_of(q) for q in fam["nfwe"]]
        out["nfwe"] = {
            "c": xp.stack([xp.stack([a(pc["c"][0]), a(pc["c"][1])]) for pc in pcs]),
            "q": st([pc["q"] for pc in pcs]),
            "phi": st([pc["phi"] for pc in pcs]),
            "ks": st([pc["ks"] for pc in pcs]),
            "rs": st([pc["rs"] for pc in pcs]),
        }
    return out


# ============================================================================ static tables
def _pie_unit_M(x):
    """Unit cored isothermal (core 1, B = 1): sup_u |D^2 alpha[u,u]| at x = r / c (closed form)."""
    S = jnp.sqrt(x * x + 1.0)
    kap = 0.5 / S
    dkap = -0.5 * x / S**3
    gam = 0.5 * x * x / (S * (S + 1.0) ** 2)
    P = 2 * dkap + 2 * gam / x
    Q = -2 * gam / x
    return _m_from_pq(P, Q)


def _m_from_pq(P, Q):
    a = (P - Q) ** 2 - 4 * Q**2
    b = 2 * Q * (P - Q) + 4 * Q**2
    c = Q**2
    best = jnp.maximum(c, P**2)
    asafe = jnp.where(a == 0, -1.0, a)
    ts = -b / (2 * asafe)
    vert = c - b**2 / (4 * asafe)
    ok = (a < 0) & (ts > 0) & (ts < 1)
    return jnp.sqrt(jnp.where(ok, jnp.maximum(best, vert), best))


def _sie_constants_q(qs, n_phi=1801, n_psi=720):
    """Exact (autodiff) angular sups C_M, C_L, C_A per unit Einstein radius at axis ratios qs."""
    phis = np.linspace(0.0, 0.5 * np.pi, n_phi)
    pts = np.stack([np.sin(phis), np.cos(phis)], 1)  # r = 1, (y, x), first quadrant (SIE symmetric)
    psis = np.linspace(0.0, np.pi, n_psi, endpoint=False)
    uy, ux = np.sin(psis), np.cos(psis)

    def alpha(pt, q):
        ay, ax = _sie_frame(pt[0], pt[1], q, 1.0)
        return jnp.stack([ay, ax])

    J = jax.jit(jax.vmap(jax.jacfwd(alpha), in_axes=(0, None)))
    H = jax.jit(jax.vmap(jax.hessian(alpha), in_axes=(0, None)))
    A = jax.jit(jax.vmap(alpha, in_axes=(0, None)))
    CM, CL, CA = [], [], []
    for q in qs:
        h = np.asarray(H(pts, float(q)))  # (n, comp, i, j)
        v = (
            h[:, :, 0, 0, None] * uy**2
            + 2 * h[:, :, 0, 1, None] * uy * ux
            + h[:, :, 1, 1, None] * ux**2
        )
        CM.append(float(np.sqrt((v**2).sum(1)).max()))
        j = np.asarray(J(pts, float(q)))
        CL.append(float(np.linalg.norm(j, ord=2, axis=(1, 2)).max()))
        a = np.asarray(A(pts, float(q)))
        CA.append(float(np.hypot(a[:, 0], a[:, 1]).max()))
    return np.array(CM), np.array(CL), np.array(CA)


def build_tables(path=TABLE_FILE, force=False):
    """Static tables (numpy). Cached in results/certified_jax_tables.npz."""
    if path.exists() and not force:
        return dict(np.load(path))
    t = {}
    nfw = B.nfw_unit_table()
    d0 = B.dpie_unit_table(0.0)
    for name, tab in (("nfw", nfw), ("d0", d0)):
        t[name + "_M_up"] = tab.M_up
        t[name + "_L_up"] = tab.L_up
        t[name + "_A_up"] = tab.A_up
        t[name + "_A_dn"] = tab.A_dn
        t[name + "_A_max"] = np.array(tab.A.max())
        t[name + "_safety"] = np.array(tab.safety)
        t[name + "_x_sing"] = np.array(tab.x_sing)
    t["nfw_a_u_cut"] = np.array(float(B.nfw_unit_parts(np.array([1e-6]))[0, 0]))
    # cored isothermal: unimodal M_u(x), peak x*
    xs = 10 ** np.linspace(-6, 6, 240001)
    M = np.asarray(_pie_unit_M(jnp.asarray(xs)))
    k = int(np.argmax(M))
    inc = np.diff(M[: k + 1])
    dec = np.diff(M[k:])
    t["pie_unimodal_ok"] = np.array(
        bool((inc >= -1e-14 * M[k]).all() and (dec <= 1e-14 * M[k]).all())
    )
    lr = float(np.max(np.abs(np.diff(np.log(M[max(k - 2, 0) : k + 3])))))
    t["pie_x_star"] = np.array(
        xs[max(k - 1, 0)]
    )  # M_u decreasing beyond xs[k+1]; use the node below
    t["pie_x_star_hi"] = np.array(xs[min(k + 1, len(xs) - 1)])
    t["pie_M_max"] = np.array(M[k] * math.exp(2 * lr) * (1 + 1e-9))
    # SIE angular constants vs axis ratio
    qs = np.exp(np.linspace(math.log(SIE_Q_MIN), 0.0, 2001))
    CM, CL, CA = _sie_constants_q(qs)
    t["sie_q"] = qs
    for name, v in (("CM", CM), ("CL", CL), ("CA", CA)):
        lr = np.abs(np.diff(np.log(v)))
        t["sie_" + name + "_node"] = v
        t["sie_" + name] = np.maximum(v[:-1], v[1:]) * np.exp(lr) * SIE_TABLE_SAFETY  # per interval
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **t)
    return t


# ============================================================================ bound evaluation
def _floor_idx(x):
    k = jnp.floor(jnp.log(jnp.maximum(x, 1e-300) / X_LO) / LOG_RHO)
    return jnp.clip(k, 0, N_X - 1).astype(jnp.int32)


def _ceil_idx(x):
    k = jnp.ceil(jnp.log(jnp.maximum(x, 1e-300) / X_LO) / LOG_RHO)
    return jnp.clip(k, 0, N_X - 1).astype(jnp.int32)


def _table_eps(tab, safety, x_sing, A_max_u, xd, xD, R_u, s_u, rows=None):
    """eps (unit amplitude, unit length) from a radial table; xd, xD, R_u, s_u in units of the length.
    tab: dict M_up, L_up, A_up, A_dn of shape (N,) (shared) or (n, N) with rows (n,1) for per-profile tables."""
    kd = _floor_idx(xd)
    kD = _ceil_idx(xD)
    if rows is None:
        Mu, Lu, Au, Ad = tab["M_up"][kd], tab["L_up"][kd], tab["A_up"][kd], tab["A_dn"][kD]
    else:
        g = lambda arr, k: jnp.take_along_axis(arr, k, axis=1)
        Mu, Lu, Au, Ad = (
            g(tab["M_up"], kd),
            g(tab["L_up"], kd),
            g(tab["A_up"], kd),
            g(tab["A_dn"], kD),
        )
    Mv = jnp.where(xd < x_sing, jnp.inf, Mu * safety)
    Lv = jnp.where(xd < x_sing, jnp.inf, Lu * safety)
    dn = jnp.where(xD >= X_HI, A_max_u, Ad)
    Av = jnp.minimum(Au, dn) * safety
    return jnp.minimum(jnp.minimum(Mv * (R_u * R_u / 2), Lv * s_u), 2 * Av)


def _pie_eps(c, d, D, R, s, x_star, M_max):
    """Cored isothermal (core c > 0, B = 1) interpolation-error bound, closed form."""
    x = d / c
    M = jnp.where(x < x_star, M_max, _pie_unit_M(jnp.maximum(x, x_star)) * PIE_SAFETY) / (c * c)
    L = PIE_SAFETY / (jnp.sqrt(d * d + c * c) + c)
    A = PIE_SAFETY * D / (jnp.sqrt(D * D + c * c) + c)
    return jnp.minimum(jnp.minimum(M * (R * R / 2), L * s), 2 * A)


def _dpie_noise(rv, ra, rs, b0, A_max):
    K = jnp.abs(b0 * rs / (rs - ra))  # phase 5: |K| (review finding 2)
    Sa, Ss = jnp.sqrt(rv * rv + ra * ra), jnp.sqrt(rv * rv + rs * rs)
    return 16 * EPS * K * (Sa + Ss) / rv + 8 * EPS * A_max


def _nfw_noise(r, rs, amp, a_u_cut):
    x = r / rs
    main = (
        amp
        * 64
        * EPS
        * (jnp.abs(jnp.log(jnp.maximum(x, 1e-300) / 2)) + 2)
        / jnp.minimum(jnp.maximum(x, 1e-6), 1.0)
    )
    return jnp.where(x < 1e-6, amp * a_u_cut * 1.01 + main, main)


# Phase 4 noise model (PyAutoGalaxy bf4d9552 and backend B, which now agree to round-off; checked against mpmath in
# scripts/test_centre_p4.py at r = 0 and 1e-12" ... 1e3 scales): no centre singularity in any error term.
def _dpie_noise_p4(ra, rs, b0, A_max):
    """|alpha_impl - alpha_exact| <= 32 eps K + 8 eps A_max, K = b0 rs / (rs - ra): the factor
    1/(Sa + ra) - 1/(Ss + rs) (library) or K (dS + rs - ra) / ((Sa + ra)(Ss + rs)) (B) has relative error of a few eps
    per term and is multiplied by r <= Sa + ra and r <= Ss + rs."""
    K = jnp.abs(b0 * rs / (rs - ra))  # phase 5: |K| (review finding 2)
    return 32 * EPS * K + 8 * EPS * A_max


def _nfw_noise_p4(r, rs, amp):
    """64 eps amp (|ln(x/2)| + 2), x = r / rs: the phase-1 formula without the 1/min(x, 1) growth and without the
    zero-guard jump (bf4d9552 evaluates h(x)/x cancellation-free below x = 0.5 and returns exactly 0 at x = 0)."""
    x = r / rs
    return amp * 64 * EPS * (jnp.abs(jnp.log(jnp.maximum(x, 1e-300) / 2)) + 2)


def noise_point(fam, p, r, bounds=None):
    """Phase-4 noise bound per profile at distance r (n_f, N) from each centre, for the property test only."""
    if fam == "sis":
        return 8 * EPS * p["b"][:, None] + 0 * r
    if fam == "sie":
        CA = bounds.sie_C(p, {})[2][:, None]
        return 16 * EPS * CA + 0 * r
    if fam == "dpie":
        return (
            _dpie_noise_p4(
                p["ra"][:, None],
                p["rs"][:, None],
                p["b0"][:, None],
                bounds._dpie_A_max(p, {})[:, None],
            )
            + 0 * r
        )
    if fam == "nfw":
        return _nfw_noise_p4(r, p["rs"][:, None], (p["ks"] * p["rs"])[:, None])
    raise ValueError(fam)


class Bounds:
    """eps_T pieces for stacked parameters. mode: "jax" | "np"; repaired: cap dPIE / NFW noise (backend B)."""

    def __init__(self, tables: dict, mode="jax", repaired=True):
        self.mode, self.repaired = mode, repaired
        T = {k: jnp.asarray(v) for k, v in tables.items()}
        self.nfw = {k: T["nfw_" + k] for k in ("M_up", "L_up", "A_up", "A_dn")}
        self.d0 = {k: T["d0_" + k] for k in ("M_up", "L_up", "A_up", "A_dn")}
        self.t = T
        self.sie_lnq0 = float(np.log(tables["sie_q"][0]))
        self.sie_dlnq = float(np.log(tables["sie_q"][1]) - np.log(tables["sie_q"][0]))
        self.n_sie = len(tables["sie_q"])
        self._pie = None
        self._nfwe = None
        self.pair_c0 = (
            False  # phase 6 (token pc): C0 of a cored dPIE taken over the pair, not piece by piece
        )

    @property
    def pie(self):
        """2026-11-30: bounds of the elliptical-dPIE pieces (pie_elliptical.PieBounds; tables built on first use)."""
        if self._pie is None:
            import pie_elliptical as PE

            ca = lambda q: self.sie_C({"q": q, "b": jnp.ones_like(q)}, {})[2]
            self._pie = PE.PieBounds(PE.build_pie_tables(), ca)
        return self._pie

    @property
    def nfwe(self):
        """Phase 8: bounds of the elliptical NFWs (nfw_elliptical_bounds.NfweBounds; results/elliptical_nfw/nfw_tables.npz)."""
        if self._nfwe is None:
            import nfw_elliptical_bounds as NB

            self._nfwe = NB.NfweBounds()
        return self._nfwe

    # --- per-family amplitudes (also used by delta_fp) ---
    def sie_C(self, p, bdata):
        if self.mode == "np":
            return bdata["sie_C"][:, 0], bdata["sie_C"][:, 1], bdata["sie_C"][:, 2]
        q = p["q"]
        i = jnp.clip(
            jnp.floor((jnp.log(jnp.maximum(q, 1e-300)) - self.sie_lnq0) / self.sie_dlnq),
            0,
            self.n_sie - 2,
        ).astype(jnp.int32)
        bad = q < SIE_Q_MIN * (1 - 1e-12)
        f = lambda name: jnp.where(
            bad, jnp.inf, self.t["sie_" + name][i] * jnp.abs(p["b"])
        )  # phase 5: |b|
        return f("CM"), f("CL"), f("CA")

    def A_max_sum(self, params, bdata, half):
        tot = 0.0
        p = params["sis"]
        tot = tot + jnp.sum(jnp.abs(p["b"]))
        p = params["sie"]
        if p["b"].shape[0]:
            tot = tot + jnp.sum(self.sie_C(p, bdata)[2])
        p = params["dpie"]
        if p["b0"].shape[0]:
            tot = tot + jnp.sum(self._dpie_A_max(p, bdata))
        p = params["nfw"]
        if p["ks"].shape[0]:
            tot = (
                tot
                + jnp.sum(jnp.abs(p["ks"]) * p["rs"]) * self.t["nfw_A_max"] * self.t["nfw_safety"]
            )
        p = params.get("pie")  # 2026-11-30
        if p is not None and p["amp"].shape[0]:
            tot = tot + jnp.sum(self.pie.CA(p))
        p = params.get("nfwe")  # phase 8
        if p is not None and p["ks"].shape[0]:
            tot = tot + jnp.sum(self.nfwe.CA(p))
        p = params["shear"]
        n_sh = p["g1"].shape[0]
        if n_sh:
            if self.mode == "np":
                tot = tot + n_sh * math.hypot(0.1, 0.1) * 2 * half
            else:
                tot = (
                    tot
                    + jnp.sum(jnp.maximum(jnp.hypot(p["g1"], p["g2"]), math.hypot(0.1, 0.1)))
                    * 2
                    * half
                )
        return tot

    def _dpie_A_max(self, p, bdata):
        if self.mode == "np":
            return p["b0"] * bdata["dpie_A_max_u"] * bdata["dpie_safety"]
        zero = self.t["d0_A_max"] * self.t["d0_safety"] * jnp.abs(p["b0"])  # phase 5: |b0|
        cored = jnp.abs(p["b0"] * p["rs"] / (p["rs"] - p["ra"])) * PIE_SAFETY  # phase 5: |K|
        return jnp.where(p["ra"] == 0, zero, cored)

    def delta_fp(self, params, bdata, half, ratio, n_profiles):
        amax = self.A_max_sum(params, bdata, half)
        return 4 * EPS * (n_profiles + 4) * (half * 2 + ratio * amax + 1.0)

    # --- M over a ball (Lipschitz constant of D alpha, bounds.py C2 envelope): ball test ---
    def input_noise_ball(self, params, x, rho):
        """Phase 5 (2026-11-30): sum_p L_up_p(|x - c_p| - rho) 8 eps (|x| + |c_p| + rho) for points x (N,2), radii rho (N,):
        the error from rounding x - c_p (and the rotation) before the deflection is evaluated, i.e. alpha_p evaluated at a
        point displaced by <= 8 eps (|x| + |c_p|). Negligible except near a tiny core or a zero-core centre, where L is
        large; the ball test's point noise (NOISE_CAP per profile) did not include it."""
        N = x.shape[0]
        tot = jnp.zeros(N)
        xa = jnp.sqrt((x**2).sum(-1))

        def geo(c):
            d = jnp.maximum(jnp.sqrt(((x[None] - c[:, None]) ** 2).sum(-1)) - rho[None], 0.0)
            w = 8 * EPS * (xa[None] + jnp.sqrt((c**2).sum(-1))[:, None] + rho[None])
            return d, w

        p = params["sis"]
        if p["b"].shape[0]:
            d, w = geo(p["c"])
            b = jnp.abs(p["b"])[:, None]
            tot = tot + (jnp.where(d < 1e-6 * b, jnp.inf, b / jnp.maximum(d, 1e-300)) * w).sum(0)
        p = params["sie"]
        if p["b"].shape[0]:
            d, w = geo(p["c"])
            b = jnp.abs(p["b"])[:, None]
            CL = self.sie_C(p, {})[1][:, None]
            tot = tot + (jnp.where(d < 1e-6 * b, jnp.inf, CL / jnp.maximum(d, 1e-300)) * w).sum(0)
        p = params["dpie"]
        if p["b0"].shape[0]:
            d, w = geo(p["c"])
            ra, rs, b0 = p["ra"][:, None], p["rs"][:, None], p["b0"][:, None]
            xd = d / rs
            l0 = (
                jnp.where(xd < X_LO, jnp.inf, self.d0["L_up"][_floor_idx(xd)] * self.t["d0_safety"])
                * jnp.abs(b0)
                / rs
            )
            K = jnp.abs(b0 * rs / (rs - ra))
            ras = jnp.where(ra > 0, ra, 1.0)
            lc = (
                K
                * PIE_SAFETY
                * (
                    1.0 / (jnp.sqrt(d * d + ras * ras) + ras)
                    + 1.0 / (jnp.sqrt(d * d + rs * rs) + rs)
                )
            )
            tot = tot + (jnp.where(ra == 0, l0, lc) * w).sum(0)
        p = params["nfw"]
        if p["ks"].shape[0]:
            d, w = geo(p["c"])
            rs, ks = p["rs"][:, None], p["ks"][:, None]
            xd = d / rs
            l = jnp.where(
                xd < self.t["nfw_x_sing"],
                jnp.inf,
                self.nfw["L_up"][_floor_idx(xd)] * self.t["nfw_safety"],
            ) * jnp.abs(ks)
            tot = tot + (l * w).sum(0)
        p = params.get("pie")
        if p is not None and p["amp"].shape[0]:
            d, w = geo(p["c"])
            tot = tot + (self.pie.L_up(p, d) * w).sum(0)
        p = params.get("nfwe")  # phase 8: finite branch at the cusp (noise_input)
        if p is not None and p["ks"].shape[0]:
            d, w = geo(p["c"])
            tot = tot + self.nfwe.noise_input(p, d, w / (8 * EPS)).sum(0)
        return tot

    def M_ball(self, params, x, rho, excl=None):
        """sum_p M_up_p(max(|x - c_p| - rho, 0)) for points x (N,2), radii rho (N,) (profile units, jax-mode
        envelopes; inf if the ball reaches a singular centre or a table's singular range).
        excl (phase 3): dict family -> (N,) index of one profile per point to leave out (-1: none)."""
        N = x.shape[0]
        tot = jnp.zeros(N)

        def keep_(fam, v):
            if excl is None:
                return v
            m = jnp.arange(v.shape[0])[:, None] == excl.get(fam, jnp.full((N,), -1))[None, :]
            return jnp.where(m, 0.0, v)

        def dist(c):
            return jnp.maximum(jnp.sqrt(((x[None] - c[:, None]) ** 2).sum(-1)) - rho[None], 0.0)

        p = params["sis"]
        if p["b"].shape[0]:
            d = dist(p["c"])
            b = jnp.abs(p["b"])[:, None]
            tot = tot + keep_(
                "sis",
                jnp.where(d < 1e-6 * b, jnp.inf, (2 / SQRT3) * b / jnp.maximum(d, 1e-300) ** 2),
            ).sum(0)
        p = params["sie"]
        if p["b"].shape[0]:
            d = dist(p["c"])
            b = jnp.abs(p["b"])[:, None]
            CM = self.sie_C(p, {})[0][:, None] if self.mode != "np" else None
            tot = tot + keep_(
                "sie", jnp.where(d < 1e-6 * b, jnp.inf, CM / jnp.maximum(d, 1e-300) ** 2)
            ).sum(0)
        p = params["dpie"]
        if p["b0"].shape[0]:
            d = dist(p["c"])
            ra, rs, b0 = p["ra"][:, None], p["rs"][:, None], p["b0"][:, None]
            xd = d / rs
            m0 = (
                jnp.where(xd < X_LO, jnp.inf, self.d0["M_up"][_floor_idx(xd)] * self.t["d0_safety"])
                * jnp.abs(b0)
                / rs**2
            )
            K = jnp.abs(b0 * rs / (rs - ra))  # phase 5: |K|
            xs_, Mm = self.t["pie_x_star_hi"], self.t["pie_M_max"]

            def mpie(c):
                xx = d / c
                return jnp.where(xx < xs_, Mm, _pie_unit_M(jnp.maximum(xx, xs_)) * PIE_SAFETY) / (
                    c * c
                )

            ras = jnp.where(ra > 0, ra, 1.0)
            mc = K * (mpie(ras) + mpie(rs))
            tot = tot + keep_("dpie", jnp.where(ra == 0, m0, mc)).sum(0)
        p = params["nfw"]
        if p["ks"].shape[0]:
            d = dist(p["c"])
            rs, ks = p["rs"][:, None], p["ks"][:, None]
            xd = d / rs
            m = (
                jnp.where(
                    xd < self.t["nfw_x_sing"],
                    jnp.inf,
                    self.nfw["M_up"][_floor_idx(xd)] * self.t["nfw_safety"],
                )
                * jnp.abs(ks)
                / rs
            )
            tot = tot + keep_("nfw", m).sum(0)
        p = params.get("pie")  # 2026-11-30: elliptical dPIE pieces (regular)
        if p is not None and p["amp"].shape[0]:
            tot = tot + keep_("pie", self.pie.M_up(p, dist(p["c"]))).sum(0)
        p = params.get("nfwe")  # phase 8: inf within 1e-14 r_s of the centre
        if p is not None and p["ks"].shape[0]:
            tot = tot + keep_("nfwe", self.nfwe.M_up(p, dist(p["c"]))).sum(0)
        return tot

    # --- eps over triangles ---
    def eps_parts(self, params, bdata, g, V, s, excl=None):
        """Unscaled (tot, noise), each (N,), for equilateral triangles V (N,3,2) with centroids g, side s.

        excl: optional dict family -> (N,) int, the index (within that family) of one profile to leave out
        per triangle (-1: none). Then also returns (tot_rest, noise_rest) = the sums without that profile
        (used by the singular-centre cut test)."""
        R = s / SQRT3
        N = g.shape[0]
        tot = jnp.zeros(N)
        noise = jnp.zeros(N)
        acc = {"tr": jnp.zeros(N), "nr": jnp.zeros(N)}

        def add_rest(fam, e, nz):
            if excl is None:
                return
            m = jnp.arange(e.shape[0])[:, None] == excl.get(fam, jnp.full((N,), -1))[None, :]
            acc["tr"] = acc["tr"] + jnp.where(m, 0.0, e).sum(0)
            acc["nr"] = acc["nr"] + jnp.where(m, 0.0, jnp.broadcast_to(nz, e.shape)).sum(0)

        def geom(c):
            dist = jnp.sqrt(
                (g[None, :, 0] - c[:, None, 0]) ** 2 + (g[None, :, 1] - c[:, None, 1]) ** 2
            )
            d = jnp.maximum(dist - R, 0.0)
            D = dist + R
            rv = jnp.abs(dist - R)
            if CENTRE_WORKAROUNDS:  # phase 4: no noise term diverges at a centre any more
                vd = jnp.sqrt(
                    (V[None, :, :, 0] - c[:, None, None, 0]) ** 2
                    + (V[None, :, :, 1] - c[:, None, None, 1]) ** 2
                ).min(-1)
                rv = jnp.where(rv < 1e-6, vd, rv)
            return d, D, rv

        p = params["sis"]
        if p["b"].shape[0]:
            d, D, rv = geom(p["c"])
            b = jnp.abs(p["b"])[:, None]  # phase 5: |b|
            sing = d < 1e-6 * b
            dd = jnp.where(sing, 1.0, d)
            M = jnp.where(sing, jnp.inf, (2 / SQRT3) * b / dd**2)
            L = jnp.where(sing, jnp.inf, b / dd)
            e = jnp.minimum(jnp.minimum(M * (R * R / 2), L * s), 2 * b)
            tot = tot + e.sum(0)
            nz = 8 * EPS * b + 0 * rv
            noise = noise + nz.sum(0)
            add_rest("sis", e, nz)
        p = params["sie"]
        if p["b"].shape[0]:
            d, D, rv = geom(p["c"])
            CM, CL, CA = [v[:, None] for v in self.sie_C(p, bdata)]
            b = jnp.abs(p["b"])[:, None]
            sing = d < 1e-6 * b
            dd = jnp.where(sing, 1.0, d)
            M = jnp.where(sing, jnp.inf, CM / dd**2)
            L = jnp.where(sing, jnp.inf, CL / dd)
            e = jnp.minimum(jnp.minimum(M * (R * R / 2), L * s), 2 * CA)
            tot = tot + e.sum(0)
            q = p["q"][:, None]
            if CENTRE_WORKAROUNDS:
                nz = 2 * CA * 1e-16 / (q * q * rv * rv) + 16 * EPS * CA
            else:  # phase 4: no regulariser in the library or in backend B
                nz = 16 * EPS * CA + 0 * rv
            noise = noise + nz.sum(0)
            add_rest("sie", e, nz)
        p = params["dpie"]
        if p["b0"].shape[0]:
            d, D, rv = geom(p["c"])
            ra, rs, b0 = p["ra"][:, None], p["rs"][:, None], p["b0"][:, None]
            if self.mode == "np":
                tab = {k: bdata["dpie_" + k] for k in ("M_up", "L_up", "A_up", "A_dn")}
                e = b0 * _table_eps(
                    tab,
                    bdata["dpie_safety"][:, None],
                    X_LO,
                    bdata["dpie_A_max_u"][:, None],
                    d / rs,
                    D / rs,
                    R / rs,
                    s / rs,
                    rows=True,
                )
            else:
                e0 = jnp.abs(b0) * _table_eps(
                    self.d0,
                    self.t["d0_safety"],
                    X_LO,
                    self.t["d0_A_max"],
                    d / rs,
                    D / rs,
                    R / rs,
                    s / rs,
                )
                K = jnp.abs(b0 * rs / (rs - ra))  # phase 5: |K| (ra > rs gives K < 0)
                ras = jnp.where(ra > 0, ra, 1.0)
                xs_, Mm = self.t["pie_x_star_hi"], self.t["pie_M_max"]
                ec = K * (_pie_eps(ras, d, D, R, s, xs_, Mm) + _pie_eps(rs, d, D, R, s, xs_, Mm))
                if self.pair_c0:
                    # phase 6: |alpha| = |K| [r/(S1+c1) - r/(S2+c2)] <= |K| r/(S1+c1) <= |K| D/(S1(D)+c1), c1 = min(ra, rs)
                    c1 = jnp.minimum(ras, rs)
                    ec = jnp.minimum(ec, 2 * K * PIE_SAFETY * D / (jnp.sqrt(D * D + c1 * c1) + c1))
                e = jnp.where(ra == 0, e0, ec)
            tot = tot + e.sum(0)
            if CENTRE_WORKAROUNDS:
                nz = _dpie_noise(rv, ra, rs, b0, self._dpie_A_max(p, bdata)[:, None])
                if self.repaired:
                    nz = jnp.minimum(nz, NOISE_CAP)
            else:  # phase 4: same (capped-free) formula for backends A and B
                nz = _dpie_noise_p4(ra, rs, b0, self._dpie_A_max(p, bdata)[:, None]) + 0 * rv
            noise = noise + nz.sum(0)
            add_rest("dpie", e, nz)
        p = params["nfw"]
        if p["ks"].shape[0]:
            d, D, rv = geom(p["c"])
            rs, ks = p["rs"][:, None], p["ks"][:, None]
            amp = jnp.abs(ks) * rs  # phase 5: |kappa_s|
            e = amp * _table_eps(
                self.nfw,
                self.t["nfw_safety"],
                self.t["nfw_x_sing"],
                self.t["nfw_A_max"],
                d / rs,
                D / rs,
                R / rs,
                s / rs,
            )
            tot = tot + e.sum(0)
            if CENTRE_WORKAROUNDS:
                nz = _nfw_noise(rv, rs, amp, self.t["nfw_a_u_cut"])
                if self.mode != "np":
                    nz = jnp.maximum(nz, _nfw_noise(D, rs, amp, self.t["nfw_a_u_cut"]))
                if self.repaired:
                    nz = jnp.minimum(nz, NOISE_CAP)
            else:  # phase 4: |ln(x/2)| is largest at an end of [rv, D]
                nz = jnp.maximum(_nfw_noise_p4(rv, rs, amp), _nfw_noise_p4(D, rs, amp))
            noise = noise + nz.sum(0)
            add_rest("nfw", e, nz)
        p = params.get("pie")  # 2026-11-30: elliptical dPIE pieces
        if p is not None and p["amp"].shape[0]:
            d, D, rv = geom(p["c"])
            e = self.pie.eps(p, d, D, R, s)
            e_orig = e
            paired = self.pair_c0 and ("pair" in p)
            if paired:
                # phase 6 (token pc): a cored elliptical dPIE = +K PIE(c_s) - K PIE(c_b), c_s < c_b. In the profile frame each
                # component of PIE(c) has the sign of x' (y') and a magnitude that decreases with c (psi_c + s, psi_c + q^2 s
                # increase with c), so |PIE(c_s) - PIE(c_b)| <= |PIE(c_s)| componentwise and |alpha_pair| <= |K| |PIE(c_s)| <=
                # |K| min(C_A(q), l(q, 0) D / c_s) on the cell: C0 of the pair = 2 x that. The pair's bound is put on the
                # small-core piece (min(e_s + e_b, C0_pair)); the large-core piece then carries 0.
                pr = p["pair"]
                has = pr >= 0
                prc = jnp.clip(pr, 0, None)
                small = has & (p["core"] < p["core"][prc])
                l0 = self.pie.L_up(p, jnp.zeros_like(d))
                A_s = jnp.minimum(self.pie.CA(p)[:, None], l0 * D)
                A_s = jnp.where(self.pie._bad(p["q"])[:, None], jnp.inf, A_s)
                e_pair = jnp.minimum(e + e[prc], 2 * A_s)
                e = jnp.where(small[:, None], e_pair, jnp.where(has[:, None], 0.0, e))
            tot = tot + e.sum(0)
            xabs = (
                jnp.sqrt((p["c"] ** 2).sum(-1))[:, None] * 2.0 + D
            )  # >= |x| + |c| for every point of the cell
            nz = self.pie.noise(p)[:, None] + self.pie.noise_input(p, d, xabs)
            noise = noise + nz.sum(0)
            if paired and excl is not None and "pie" in excl:
                # rest without piece k: if k is a pair's small piece, its partner's own bound comes back
                k = excl["pie"]
                m = jnp.arange(e.shape[0])[:, None] == k[None, :]
                kk = jnp.clip(k, 0, e.shape[0] - 1)
                back = jnp.where((k >= 0) & small[kk], e_orig[prc[kk], jnp.arange(N)], 0.0)
                acc["tr"] = acc["tr"] + jnp.where(m, 0.0, e).sum(0) + back
                acc["nr"] = acc["nr"] + jnp.where(m, 0.0, jnp.broadcast_to(nz, e.shape)).sum(0)
            else:
                add_rest("pie", e, nz)
        p = params.get("nfwe")  # phase 8: elliptical NFW (regular; C0 at the cusp)
        if p is not None and p["ks"].shape[0]:
            d, D, rv = geom(p["c"])
            e = self.nfwe.eps(p, d, D, R, s)
            tot = tot + e.sum(0)
            xabs = jnp.sqrt((p["c"] ** 2).sum(-1))[:, None] * 2.0 + D  # >= |x| + |c| on the cell
            nz = self.nfwe.noise(p)[:, None] + self.nfwe.noise_input(p, d, xabs)
            noise = noise + nz.sum(0)
            add_rest("nfwe", e, nz)
        if excl is not None:
            return tot, noise, acc["tr"], acc["nr"]
        return tot, noise


def _empty(fam):
    z2, z1 = jnp.zeros((0, 2)), jnp.zeros((0,))
    return {
        "sis": {"c": z2, "b": z1},
        "sie": {"c": z2, "b": z1, "q": z1, "phi": z1},
        "dpie": {"c": z2, "ra": z1, "rs": z1, "b0": z1},
        "nfw": {"c": z2, "ks": z1, "rs": z1},
        "shear": {"g1": z1, "g2": z1},
        "pie": {"c": z2, "q": z1, "phi": z1, "core": z1, "amp": z1},
        "nfwe": {"c": z2, "q": z1, "phi": z1, "ks": z1, "rs": z1},
    }[fam]


def domain_ok(params):
    """Phase 5 (review finding 2): TRACED parameter-domain predicate (a scalar bool; under jit the parameters are
    tracers, so no Python-side check could run). False -> the solve reports refused = True (counted as flagged).
    sis b > 0; sie b > 0, 0 < q <= 1; dpie b0 > 0, ra >= 0, rs > 0, ra != rs; nfw kappa_s > 0, rs > 0; elliptical-dPIE
    pieces core > 0, amp != 0, 0 < q <= 1; shear finite; every centre finite."""
    ok = jnp.array(True)
    fin = lambda v: jnp.all(jnp.isfinite(v))
    p = params.get("sis")
    if p is not None and p["b"].shape[0]:
        ok = ok & fin(p["c"]) & fin(p["b"]) & jnp.all(p["b"] > 0)
    p = params.get("sie")
    if p is not None and p["b"].shape[0]:
        ok = (
            ok
            & fin(p["c"])
            & fin(p["b"])
            & fin(p["q"])
            & fin(p["phi"])
            & jnp.all(p["b"] > 0)
            & jnp.all(p["q"] > 0)
            & jnp.all(p["q"] <= 1)
        )
    p = params.get("dpie")
    if p is not None and p["b0"].shape[0]:
        ok = (
            ok
            & fin(p["c"])
            & fin(p["b0"])
            & fin(p["ra"])
            & fin(p["rs"])
            & jnp.all(p["b0"] > 0)
            & jnp.all(p["ra"] >= 0)
            & jnp.all(p["rs"] > 0)
            & jnp.all(p["ra"] != p["rs"])
        )
    p = params.get("nfw")
    if p is not None and p["ks"].shape[0]:
        ok = (
            ok
            & fin(p["c"])
            & fin(p["ks"])
            & fin(p["rs"])
            & jnp.all(p["ks"] > 0)
            & jnp.all(p["rs"] > 0)
        )
    p = params.get("pie")
    if p is not None and p["amp"].shape[0]:
        ok = (
            ok
            & fin(p["c"])
            & fin(p["amp"])
            & fin(p["core"])
            & fin(p["q"])
            & fin(p["phi"])
            & jnp.all(p["amp"] != 0)
            & jnp.all(p["core"] > 0)
            & jnp.all(p["q"] > 0)
            & jnp.all(p["q"] <= 1)
        )
    p = params.get("nfwe")  # phase 8: 0.2 <= q <= 1, kappa_s > 0, r_s > 0
    if p is not None and p["ks"].shape[0]:
        import nfw_elliptical_bounds as NB

        ok = (
            ok
            & fin(p["c"])
            & fin(p["ks"])
            & fin(p["rs"])
            & fin(p["q"])
            & fin(p["phi"])
            & jnp.all(p["ks"] > 0)
            & jnp.all(p["rs"] > 0)
            & jnp.all(p["q"] >= NB.Q_MIN * (1 - 1e-12))
            & jnp.all(p["q"] <= 1)
        )
    p = params.get("shear")
    if p is not None and p["g1"].shape[0]:
        ok = ok & fin(p["g1"]) & fin(p["g2"])
    return ok


def np_bound_data(profiles):
    """bound_mode="np": bounds.py's own per-profile numbers (cored-dPIE tables, SIE constants)."""
    fam = {f: [] for f in FAMILIES + ("edpie", "nfwe")}
    for p in profiles:
        fam[FAMILY_OF[type(p).__name__]].append(p)
    bd = {}
    if fam["dpie"]:
        tabs = [B.dpie_unit_table(float(p.ra) / float(p.rs)) for p in fam["dpie"]]
        for k in ("M_up", "L_up", "A_up", "A_dn"):
            bd["dpie_" + k] = np.stack([getattr(t, k) for t in tabs])
        bd["dpie_safety"] = np.array([t.safety for t in tabs])
        bd["dpie_A_max_u"] = np.array([t.A.max() for t in tabs])
    if fam["sie"]:
        C = []
        for p in fam["sie"]:
            pb = B.bound_for_profile(p, check=False)
            C.append([pb.C["C_M"], pb.C["C_L"], pb.C["C_A"]])
        bd["sie_C"] = np.array(C)
    return {k: jnp.asarray(v) for k, v in bd.items()}


# ============================================================================ geometry
def tri_distance(T, p):
    """Distance from p (2,) to each triangle T (N,3,2); 0 inside (closed)."""
    a, b, c = T[:, 0], T[:, 1], T[:, 2]

    def seg(u, v):
        uv = v - u
        t = jnp.clip(((p[None] - u) * uv).sum(1) / jnp.maximum((uv * uv).sum(1), 1e-300), 0, 1)
        w = p[None] - (u + t[:, None] * uv)
        return jnp.sqrt((w * w).sum(1))

    d = jnp.minimum(jnp.minimum(seg(a, b), seg(b, c)), seg(c, a))
    v0, v1, v2 = c - a, b - a, p[None] - a
    d00 = (v0 * v0).sum(1)
    d01 = (v0 * v1).sum(1)
    d02 = (v0 * v2).sum(1)
    d11 = (v1 * v1).sum(1)
    d12 = (v1 * v2).sum(1)
    den = d00 * d11 - d01 * d01
    den = jnp.where(den == 0, 1e-300, den)
    u = (d11 * d02 - d01 * d12) / den
    v = (d00 * d12 - d01 * d02) / den
    inside = (u >= 0) & (v >= 0) & (u + v <= 1)
    return jnp.where(inside, 0.0, d)


def children(V):
    a, b, c = V[:, 0], V[:, 1], V[:, 2]
    ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
    return jnp.concatenate(
        [jnp.stack(s, 1) for s in ([a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca])]
    )


def padded_field(field_, scale):
    """Phase 5 (review finding 1): the field box grown by one start scale on every side. The library's step-0
    container zig-zags along y = +-size/2 (triangles reach the edge only at their apexes); one scale (>= one triangle
    height) of padding makes the union of its triangles cover the whole box (checked by assert_covers)."""
    return {
        "origin": tuple(float(v) for v in field_["origin"]),
        "size": float(field_["size"]) + 2.0 * float(scale),
    }


def in_any_triangle(V, P):
    """(len(P),) bool: point in some closed triangle of V (N,3,2) (exact orientation tests, no tolerance)."""
    V = np.asarray(V, float)
    a, b, c = V[:, 0], V[:, 1], V[:, 2]
    out = np.zeros(len(P), bool)

    def cr(u, v, p):
        return (v[None, :, 0] - u[None, :, 0]) * (p[:, None, 1] - u[None, :, 1]) - (
            v[None, :, 1] - u[None, :, 1]
        ) * (p[:, None, 0] - u[None, :, 0])

    for i in range(0, len(P), 1000):
        p = P[i : i + 1000]
        s1, s2, s3 = cr(a, b, p), cr(b, c, p), cr(c, a, p)
        out[i : i + 1000] = (
            ((s1 >= 0) & (s2 >= 0) & (s3 >= 0)) | ((s1 <= 0) & (s2 <= 0) & (s3 <= 0))
        ).any(1)
    return out


def assert_covers(V, field_, n_edge=4001, n_inner=4000, seed=0):
    """Raise unless the triangles V cover the field box: its 4 corners, n_edge points along each edge, the edges
    moved inwards by 1e-9 x size, and n_inner random interior points."""
    o = np.asarray(field_["origin"], float)
    h = 0.5 * float(field_["size"])
    t = np.linspace(-h, h, n_edge)
    pts = []
    for e in (h, h * (1 - 1e-9)):
        for s in (-1.0, 1.0):
            pts.append(np.stack([np.full_like(t, s * e), t], 1))
            pts.append(np.stack([t, np.full_like(t, s * e)], 1))
    pts.append(np.random.default_rng(seed).uniform(-h, h, (n_inner, 2)))
    P = o + np.concatenate(pts)
    # only triangles near the box boundary can matter for the edge points: test against all (cheap enough)
    ok = in_any_triangle(V, P)
    if not ok.all():
        bad = P[~ok]
        raise AssertionError(
            f"step-0 lattice does not cover the field box: {int((~ok).sum())} of {len(P)} sample points "
            f"uncovered, e.g. {bad[:3].tolist()}"
        )
    return int(len(P))


def lattice(field_, scale, pad=False):
    """The library's step-0 lattice (as solver_certified._initial with offset 0): vertices, indices, triangles, side.
    pad=True (phase 5): built over padded_field(field_, scale), so that it covers the field box."""
    import solver_proto as sp

    if pad:
        field_ = padded_field(field_, scale)
    scfg = sp.SolverConfig(scale=scale, precision=0.001)
    lib = sp.library_solver(field_, scfg)
    tris = sp.initial_triangles(lib, field_, scfg)
    verts = np.asarray(tris.vertices, float)
    idx = np.asarray(tris.indices, np.int64)
    V = np.asarray(tris.triangles, float)
    assert np.allclose(verts[idx], V)
    return verts, idx, V, float(tris.side_length)


def select_top(keep, score, K):
    """Compact: indices of the K kept entries with the smallest score; valid mask; n_pass; overflow."""
    M = keep.shape[0]
    sc = jnp.where(keep, score, jnp.inf)
    if M < K:
        sc = jnp.concatenate([sc, jnp.full((K - M,), jnp.inf)])
    vals, ind = lax.top_k(-sc, K)
    valid = jnp.isfinite(vals)
    ind = jnp.minimum(ind, M - 1)
    n_pass = keep.sum()
    return ind, valid, n_pass, n_pass > K


# ============================================================================ singular-centre cut test
N_CUT_PHI = 720


def singular_setup(params, bounds, bdata, cored=False):
    """Zero-core (singular) profiles of a model: SIS (code 0), SIE (1), dPIE with ra = 0 (2).

    Returns None if there are none. Per candidate: centre C (cored dPIEs get an infinite centre so they are
    never selected), family code and index within the family, the rest deflection R_p = sum_{q != p}
    alpha_q(c_p) (backend-B formulas; used at a vertex that sits exactly on c_p), and for SIEs the unit
    deflection curve alpha_p(phi) at N_CUT_PHI angles (degree-0 homogeneous) with C_L for its sampling error."""
    cs_, codes, lis = [], [], []
    n = {
        f: params[f][{"sis": "b", "sie": "b", "dpie": "b0"}[f]].shape[0]
        for f in ("sis", "sie", "dpie")
    }
    if n["sis"]:
        cs_.append(params["sis"]["c"])
        codes += [0] * n["sis"]
        lis += list(range(n["sis"]))
    if n["sie"]:
        cs_.append(params["sie"]["c"])
        codes += [1] * n["sie"]
        lis += list(range(n["sie"]))
    if n["dpie"]:
        cs_.append(jnp.where((params["dpie"]["ra"] == 0)[:, None], params["dpie"]["c"], jnp.inf))
        codes += [2] * n["dpie"]
        lis += list(range(n["dpie"]))
    # phase 6 (token mc): the small-core piece +|K| PIE(c_s) of a cored elliptical dPIE (amp > 0) as a member-centre
    # candidate (code 3): alpha_p(x) lies within |K| delta(q, |x - c|/c_s) of |K| x (the unit SIE curve)
    pp = params.get("pie")
    n3 = int(pp["amp"].shape[0]) if (cored and pp is not None) else 0
    if n3:
        cs_.append(jnp.where((pp["amp"] > 0)[:, None], pp["c"], jnp.inf))
        codes += [3] * n3
        lis += list(range(n3))
    if not codes:
        return None
    C = jnp.concatenate(cs_)
    codes_np, lis_np = np.array(codes), np.array(lis)
    Cf = jnp.where(jnp.isfinite(C), C, 0.0)
    parts = defl_B_parts(params, Cf)
    R = jnp.zeros_like(Cf)
    code_of = {"sis": 0, "sie": 1, "dpie": 2}
    for fam, v in parts.items():
        if fam in code_of:
            selfm = (codes_np[None, :] == code_of[fam]) & (
                lis_np[None, :] == np.arange(v.shape[0])[:, None]
            )
            v = jnp.where(jnp.asarray(selfm)[..., None], 0.0, v)
        R = R + v.sum(0)
    out = {"C": C, "code": jnp.asarray(codes_np), "li": jnp.asarray(lis_np), "R": R, "n": n}
    if n["sie"]:
        p = params["sie"]
        phis = jnp.linspace(0.0, 2 * np.pi, N_CUT_PHI, endpoint=False)
        dy = p["b"][:, None] * jnp.sin(phis)[None]
        dx = p["b"][:, None] * jnp.cos(phis)[None]
        ph = jnp.deg2rad(p["phi"])[:, None]
        cs, sn = jnp.cos(ph), jnp.sin(ph)
        ay, ax = _sie_frame(-sn * dx + cs * dy, cs * dx + sn * dy, p["q"][:, None], p["b"][:, None])
        out["curve"] = jnp.stack([sn * ax + cs * ay, cs * ax - sn * ay], -1)  # (n_sie, NPHI, 2)
        CM, CL, CA = bounds.sie_C(p, bdata)
        if CENTRE_WORKAROUNDS:
            out["sie_err"] = (
                CL * np.pi / N_CUT_PHI
                + 2 * CA * 1e-16 / (p["q"] ** 2 * p["b"] ** 2)
                + 16 * EPS * CA
            )
        else:  # phase 4: no regulariser term
            out["sie_err"] = CL * np.pi / N_CUT_PHI + 16 * EPS * CA
        out["sie_CL"] = CL
        am = jnp.sqrt((out["curve"] ** 2).sum(-1))
        out["sie_amin"], out["sie_amax"] = am.min(1), am.max(1)
    out["n"]["pie3"] = n3
    if n3:
        bq = jnp.abs(pp["amp"])
        phis = jnp.linspace(0.0, 2 * np.pi, N_CUT_PHI, endpoint=False)
        dy = bq[:, None] * jnp.sin(phis)[None]
        dx = bq[:, None] * jnp.cos(phis)[None]
        ph = jnp.deg2rad(pp["phi"])[:, None]
        cs, sn = jnp.cos(ph), jnp.sin(ph)
        ay, ax = _sie_frame(-sn * dx + cs * dy, cs * dx + sn * dy, pp["q"][:, None], bq[:, None])
        out["curve3"] = jnp.stack([sn * ax + cs * ay, cs * ax - sn * ay], -1)  # (n_pie, NPHI, 2)
        CM3, CL3, CA3 = bounds.sie_C({"q": pp["q"], "b": bq}, {})
        out["err3"] = CL3 * np.pi / N_CUT_PHI + 16 * EPS * CA3
        out["CL3"] = CL3
        am3 = jnp.sqrt((out["curve3"] ** 2).sum(-1))
        out["amin3"], out["amax3"] = am3.min(1), am3.max(1)
    return out


def sing_select(sing, g):
    """Nearest singular candidate per triangle centroid g (N,2): code, index, centre, exclusion dict."""
    d = jnp.sqrt(((g[:, None, :] - sing["C"][None]) ** 2).sum(-1))
    d = jnp.where(jnp.isfinite(d), d, jnp.inf)
    j = jnp.argmin(d, axis=1)
    code, li = sing["code"][j], sing["li"][j]
    excl = {
        "sis": jnp.where(code == 0, li, -1),
        "sie": jnp.where(code == 1, li, -1),
        "dpie": jnp.where(code == 2, li, -1),
    }
    if sing["n"].get("pie3"):  # phase 6: code 3 (cored elliptical small-core piece)
        excl["pie"] = jnp.where(code == 3, li, -1)
    return {
        "j": j,
        "code": code,
        "li": li,
        "c": sing["C"][j],
        "ok": jnp.isfinite(jnp.min(d, axis=1)),
        "excl": excl,
    }


def _pts_tri_dist(P, F):
    """P (N,M,2) points, F (N,3,2) triangles -> (N,M) distance (0 inside)."""
    a, b, c = F[:, None, 0], F[:, None, 1], F[:, None, 2]

    def seg(u, v):
        uv = v - u
        t = jnp.clip(((P - u) * uv).sum(-1) / jnp.maximum((uv * uv).sum(-1), 1e-300), 0, 1)
        w = P - (u + t[..., None] * uv)
        return jnp.sqrt((w * w).sum(-1))

    d = jnp.minimum(jnp.minimum(seg(a, b), seg(b, c)), seg(c, a))
    cr = lambda u, v: (
        (v[..., 0] - u[..., 0]) * (P[..., 1] - u[..., 1])
        - (v[..., 1] - u[..., 1]) * (P[..., 0] - u[..., 0])
    )
    s1, s2, s3 = cr(a, b), cr(b, c), cr(c, a)
    inside = ((s1 >= 0) & (s2 >= 0) & (s3 >= 0)) | ((s1 <= 0) & (s2 <= 0) & (s3 <= 0))
    return jnp.where(inside, 0.0, d)


CUT_BLOCK = 30  # phase 3: SIE curve blocks of 30 consecutive samples (24 blocks)


def cut_exclude(
    params,
    sing,
    sel,
    V,
    T,
    g,
    s,
    beta,
    ratio,
    dfp,
    tot_rest,
    nz_rest,
    sie_refine=None,
    skip_sie=False,
):
    """(N,) bool: triangle PROVEN to hold no root of the exact model (certified-empty), by the zero-core
    profile p nearest to it.

    A root x satisfies beta = f_rest(x) - r alpha_p(x), f_rest = x - r sum_{q != p} alpha_q. Over the cell,
    f_rest lies within eps_rest = r (sum_{q != p} eps_q + noise_q) + delta_fp + rounding of the linear
    interpolant of its vertex values F_i = T_i + r alpha_p(v_i) (the implemented alpha_p cancels exactly
    up to rounding; a vertex exactly on c_p uses c_p - r R_p). So |f_rest(x) - beta| = r |alpha_p(x)| needs
      SIS:            |alpha_p| = b                      (radial test, lo = hi = b)
      dPIE ra = 0:    |alpha_p| in [a(D), a(d)]           (a decreasing; a(0) = b0)
      SIE:            alpha_p(x) on the curve alpha_p(phi) (directional: f_rest(x) on beta + r curve)
    and the cell is excluded if [dist(beta, F) - eps_rest, max_i |F_i - beta| + eps_rest] misses r [lo, hi]
    (radial), or the sampled curve beta + r alpha_p(phi_k) stays further than eps_rest + r (C_L dphi/2 +
    noise) from the triangle F (directional). Proves "no root in this cell", any |mu|.

    sie_refine = m (phase 3): the SIE directional test evaluated hierarchically, the same predicate on the
    same 720 samples. The curve is cut into 24 blocks of 30 consecutive samples; h(phi) = dist(beta + r
    alpha_p(phi), F) is r C_L-Lipschitz in phi (|d alpha_p / d phi| <= C_L on the circle of radius b), and
    every sample of a block is within pi / 24 of the block's centre sample, so a block whose centre has
    h_c - r C_L pi / 24 > thr (thr = eps_rest + r sie_err) has every sample above thr ("safe"). The m unsafe
    blocks with the smallest h_c are evaluated sample by sample. Excluded iff every block is safe or
    evaluated with all samples above thr, and at most m blocks are unsafe; otherwise NOT excluded (never
    stronger than the 720-sample test; identical whenever at most m blocks are unsafe).

    skip_sie (phase 3): SIE-coded cells get only the RADIAL pre-test with |alpha_p| in [a_min - err, a_max + err]
    (a_min, a_max: the extreme moduli of the 720 curve samples, err = sie_err): every curve sample has modulus in
    [a_min, a_max], so a cell excluded this way is also excluded by the 720-sample directional test (the radial
    exclusion implies dist(beta + r alpha_k, F) > eps_rest + r err for every k). The compacted path then runs the
    directional test on the SIE-coded cells this pre-test did not exclude."""
    R = s / SQRT3
    n = sing["n"]
    code, li, c = sel["code"], sel["li"], sel["c"]
    cf = jnp.where(jnp.isfinite(c), c, 0.0)
    dv = V - cf[:, None, :]
    r = jnp.sqrt((dv**2).sum(-1))  # (N,3)
    alpha = jnp.full(V.shape, jnp.nan)
    lo = jnp.zeros(g.shape[0])
    hi = jnp.zeros(g.shape[0])
    dist = jnp.sqrt(((g - cf) ** 2).sum(-1))
    d, D = jnp.maximum(dist - R, 0.0), dist + R
    if n["sis"]:
        b = params["sis"]["b"][jnp.clip(li, 0, n["sis"] - 1)]
        if CENTRE_WORKAROUNDS:
            a_s = b[:, None, None] * dv / r[..., None]
        else:  # phase 4: alpha_p = 0 at its centre, as defl_B and the library
            a_s = jnp.where(
                (r == 0)[..., None],
                0.0,
                b[:, None, None] * dv / jnp.where(r == 0, 1.0, r)[..., None],
            )
        alpha = jnp.where((code == 0)[:, None, None], a_s, alpha)
        lo = jnp.where(code == 0, b * (1 - 1e-12), lo)
        hi = jnp.where(code == 0, b * (1 + 1e-12), hi)
    if n["sie"]:
        p = params["sie"]
        k = jnp.clip(li, 0, n["sie"] - 1)
        if skip_sie:
            err = sing["sie_err"][k]
            lo = jnp.where(code == 1, sing["sie_amin"][k] * (1 - 1e-12) - err, lo)
            hi = jnp.where(code == 1, sing["sie_amax"][k] * (1 + 1e-12) + err, hi)
        ph = jnp.deg2rad(p["phi"][k])[:, None]
        cs, sn = jnp.cos(ph), jnp.sin(ph)
        ay, ax = _sie_frame(
            -sn * dv[..., 1] + cs * dv[..., 0],
            cs * dv[..., 1] + sn * dv[..., 0],
            p["q"][k][:, None],
            p["b"][k][:, None],
        )
        a_e = jnp.stack([sn * ax + cs * ay, cs * ax - sn * ay], -1)
        alpha = jnp.where((code == 1)[:, None, None], a_e, alpha)
    if n["dpie"]:
        p = params["dpie"]
        k = jnp.clip(li, 0, n["dpie"] - 1)
        rs, b0 = p["rs"][k], p["b0"][k]

        def a_of(rr):
            Ss = jnp.sqrt(rr * rr + rs * rs)
            return (
                b0 * (rs * rs / (Ss + rr) + rs) / (Ss + rs)
            )  # zero-core dPIE |alpha|(r), decreasing, a(0) = b0

        Ssv = jnp.sqrt(r * r + rs[:, None] ** 2)
        if CENTRE_WORKAROUNDS:
            f = (
                b0[:, None]
                * (rs[:, None] ** 2 / (Ssv + r) + rs[:, None])
                / ((Ssv + rs[:, None]) * r)
            )
        else:  # phase 4: 0 at the centre
            rz = jnp.where(r == 0, 1.0, r)
            Ssz = jnp.sqrt(rz * rz + rs[:, None] ** 2)
            f = jnp.where(
                r == 0,
                0.0,
                b0[:, None]
                * (rs[:, None] ** 2 / (Ssz + rz) + rs[:, None])
                / ((Ssz + rs[:, None]) * rz),
            )
        alpha = jnp.where((code == 2)[:, None, None], f[..., None] * dv, alpha)
        lo = jnp.where(code == 2, a_of(D) * (1 - 1e-9), lo)
        hi = jnp.where(code == 2, a_of(d) * (1 + 1e-9), hi)
    if n.get("pie3"):  # phase 6: cored elliptical small-core piece (code 3)
        import pie_elliptical as PE

        p3 = params["pie"]
        k3 = jnp.clip(li, 0, n["pie3"] - 1)
        dy3, dx3 = V[..., 0] - p3["c"][k3][:, None, 0], V[..., 1] - p3["c"][k3][:, None, 1]
        ph3 = jnp.deg2rad(p3["phi"][k3])[:, None]
        cs3, sn3 = jnp.cos(ph3), jnp.sin(ph3)
        ay3, ax3 = PE.pie_frame(
            -sn3 * dx3 + cs3 * dy3,
            cs3 * dx3 + sn3 * dy3,
            p3["q"][k3][:, None],
            p3["core"][k3][:, None],
            p3["amp"][k3][:, None],
        )
        alpha = jnp.where(
            (code == 3)[:, None, None],
            jnp.stack([sn3 * ax3 + cs3 * ay3, cs3 * ax3 - sn3 * ay3], -1),
            alpha,
        )
        dl3 = jnp.abs(p3["amp"][k3]) * sing["delta_fn"](
            p3["q"][k3], d / p3["core"][k3]
        )  # |alpha_p - |K| SIE| on the cell
        err3 = sing["err3"][k3] + dl3
        lo = jnp.where(code == 3, sing["amin3"][k3] * (1 - 1e-12) - err3, lo)
        hi = jnp.where(code == 3, sing["amax3"][k3] * (1 + 1e-12) + err3, hi)
    F = T + ratio * alpha
    if CENTRE_WORKAROUNDS:
        # phase 1-3: T is NaN at a vertex exactly on c_p (old library 0/0), so f_rest there is rebuilt from R_p
        on_c = (r == 0)[..., None]
        Rp = sing["R"][sel["j"]]
        F = jnp.where(jnp.isfinite(F), F, jnp.where(on_c, (cf - ratio * Rp)[:, None, :], jnp.nan))
    # phase 4: alpha_p(c_p) = 0 in defl_B and here, so at a vertex on c_p F = T = c_p - r R_p = f_rest(c_p) exactly
    mag = lambda u: jnp.sqrt((u**2).sum(-1))
    finv = lambda u: jnp.all(jnp.isfinite(u), -1)
    rnd = (
        4
        * EPS
        * jnp.nanmax(
            mag(V)
            + jnp.where(finv(T), mag(T), mag(F))
            + ratio * jnp.where(finv(alpha), mag(alpha), 0.0),
            axis=1,
        )
    )
    eps_r = ratio * (tot_rest + nz_rest) + dfp + rnd
    fin = jnp.all(jnp.isfinite(F.reshape(F.shape[0], -1)), 1) & jnp.isfinite(eps_r) & sel["ok"]
    Fs = jnp.where(jnp.isfinite(F), F, 0.0)
    dmin = tri_distance(Fs, beta)
    dmax = mag(Fs - beta[None, None]).max(1)
    ex = (dmin - eps_r > ratio * hi) | (dmax + eps_r < ratio * lo)
    if n["sie"] and not skip_sie:
        k = jnp.clip(li, 0, n["sie"] - 1)
        thr = eps_r + ratio * sing["sie_err"][k]
        if sie_refine is None:
            P = beta[None, None] + ratio * sing["curve"][k]  # (N, NPHI, 2)
            dm = _pts_tri_dist(P, Fs).min(1)
            ex_sie = dm > thr
        else:
            m = int(sie_refine)
            NB, BL = N_CUT_PHI // CUT_BLOCK, CUT_BLOCK
            cb = sing["curve"].reshape(sing["curve"].shape[0], NB, BL, 2)[k]  # (N, NB, BL, 2)
            hc = _pts_tri_dist(
                beta[None, None] + ratio * cb[:, :, BL // 2], Fs
            )  # (N, NB) block centres
            half_w = np.pi * BL / N_CUT_PHI  # max angle from a block centre
            safe = hc - ratio * sing["sie_CL"][k][:, None] * half_w > thr[:, None]
            n_unsafe = (~safe).sum(1)
            score = jnp.where(safe, -jnp.inf, -hc)  # unsafe first, smallest h_c first
            _, bi = lax.top_k(score, m)  # (N, m)
            sel_unsafe = ~jnp.take_along_axis(safe, bi, axis=1)
            fine = jnp.take_along_axis(cb, bi[:, :, None, None], axis=1)  # (N, m, BL, 2)
            P = (beta[None, None, None] + ratio * fine).reshape(fine.shape[0], m * BL, 2)
            df = _pts_tri_dist(P, Fs).reshape(fine.shape[0], m, BL).min(-1)
            ok = jnp.where(sel_unsafe, df > thr[:, None], True)
            ex_sie = (n_unsafe <= m) & jnp.all(ok, axis=1)
        ex = jnp.where(code == 1, ex_sie, ex)
    if n.get("pie3") and not skip_sie:  # phase 6: directional test for code 3, same predicate
        thr3 = eps_r + ratio * err3
        m = int(sie_refine) if sie_refine is not None else None
        if m is None:
            P = beta[None, None] + ratio * sing["curve3"][k3]
            ex3 = _pts_tri_dist(P, Fs).min(1) > thr3
        else:
            NB, BL = N_CUT_PHI // CUT_BLOCK, CUT_BLOCK
            cb = sing["curve3"].reshape(sing["curve3"].shape[0], NB, BL, 2)[k3]
            hc = _pts_tri_dist(beta[None, None] + ratio * cb[:, :, BL // 2], Fs)
            half_w = np.pi * BL / N_CUT_PHI
            safe = hc - ratio * sing["CL3"][k3][:, None] * half_w > thr3[:, None]
            n_unsafe = (~safe).sum(1)
            score = jnp.where(safe, -jnp.inf, -hc)
            _, bi = lax.top_k(score, m)
            sel_unsafe = ~jnp.take_along_axis(safe, bi, axis=1)
            fine = jnp.take_along_axis(cb, bi[:, :, None, None], axis=1)
            P = (beta[None, None, None] + ratio * fine).reshape(fine.shape[0], m * BL, 2)
            df = _pts_tri_dist(P, Fs).reshape(fine.shape[0], m, BL).min(-1)
            ok = jnp.where(sel_unsafe, df > thr3[:, None], True)
            ex3 = (n_unsafe <= m) & jnp.all(ok, axis=1)
        ex = jnp.where(code == 3, ex3, ex)
    return fin & ex


# ============================================================================ proven-faint cells (phase 3)
def _params_without(params, code, li, shift=1.0e3):
    """params with zero-core profile (family code, index li) removed: amplitude 0 and centre moved by
    `shift` arcsec (so its term is exactly 0 and finite everywhere)."""
    out = {f: dict(v) for f, v in params.items()}
    for fam, amp, cc in (("sis", "b", 0), ("sie", "b", 1), ("dpie", "b0", 2)):
        n = params[fam][amp].shape[0]
        if not n:
            continue
        m = (code == cc) & (jnp.arange(n) == li)
        out[fam][amp] = jnp.where(m, 0.0, params[fam][amp])
        out[fam]["c"] = jnp.where(m[:, None], params[fam]["c"] + shift, params[fam]["c"])
    return out


def faint_cells(params, bounds, sing, V, ratio, mu_min, return_parts=False):
    """(N,) bool: cell V (N,3,2) PROVEN to hold no point x (in particular no root) of the exact model with
    |mu(x)| >= mu_min, i.e. |det A(x)| > 1 / mu_min on the whole cell. mu_min = 0 gives all False.

    p = the zero-core profile nearest to the centroid g (centre c, family SIS / SIE / dPIE ra = 0); rho = the
    largest vertex distance from g (cell within the disc B(g, rho)); n(x) = (x - c) / |x - c|, t(x) its normal.
    1. D alpha_p(x) = lam(x) t t^T + mu_p(x) n n^T with, for x in the cell (d = max(|g - c| - rho, 0),
       Dm = |g - c| + rho):
         SIS          lam = b / |x - c| >= b / Dm, mu_p = 0;
         SIE          alpha_p is degree-0 homogeneous about c and D alpha_p symmetric, so D alpha_p (x - c) = 0 and
                      D alpha_p = tr(D alpha_p) t t^T, tr = 2 kappa = 2 b q / ((1 + q) psi), psi =
                      sqrt(q^2 x'^2 + y'^2) <= |x - c|: lam >= 2 b q / ((1 + q) Dm), mu_p = 0;
         dPIE ra = 0  alpha = a(r) n, a(r) = b0 (1 - r / (S + rs)), S = sqrt(r^2 + rs^2): lam = a(r) / r (decreasing)
                      >= a(Dm) / Dm, |mu_p| = |a'(r)| = b0 rs / (S (S + rs)) <= its value at d.
    2. A(x) = I - r D alpha(x) = B(x) - r lam t t^T with B(x) = I - r D alpha_rest(x) - r mu_p n n^T, and for 2x2
       matrices det(B - s t t^T) = det B - s t^T adj(B) t = det B - s n^T B n. So
       |det A(x)| >= r lam_min |n^T B(x) n| - |det B(x)|.
    3. B0 = I - r D alpha_rest(g) (autodiff of the stable backend-B formulas of the profiles q != p, smooth on the
       cell; symmetrised, the asymmetry added to delta); ||B(x) - B0|| <= delta = r (M_rest rho + max |mu_p|) +
       |B0_12 - B0_21| + 1e-8, M_rest = sum_{q != p} M_up_q(|g - c_q| - rho) (the Lipschitz constant of
       D alpha_q on the disc, the ball test's envelope).
    4. |n^T B n| >= N_lo - delta with N_lo = max(|n0^T B0 n0| - 2 h w, min |eig B0| if B0 is definite, else 0),
       n0 = n(g), w = arcsin(rho / |g - c|) (pi/2 if the disc reaches c) bounds the angle between n(x) and n0,
       h = half the eigenvalue spread of B0 (n^T B0 n = a + h cos 2(theta - phi)). |det B(x)| <= |det B0| +
       2 ||B0|| delta + delta^2.
    Faint iff N_lo - delta > 0 and mu_min (r lam_min (N_lo - delta) - |det B0| - 2 ||B0|| delta - delta^2) > 1.
    The centre itself (x = c, where alpha_p is undefined) is not a point of the exact lens map."""
    N = V.shape[0]
    g = V.mean(1)
    rho = jnp.sqrt(((V - g[:, None]) ** 2).sum(-1)).max(1)
    sel = sing_select(sing, g)
    code, li, c = sel["code"], sel["li"], sel["c"]
    cf = jnp.where(jnp.isfinite(c), c, 0.0)
    dist = jnp.sqrt(((g - cf) ** 2).sum(-1))
    d = jnp.maximum(dist - rho, 0.0)
    Dm = dist + rho
    n = sing["n"]
    lam = jnp.zeros(N)
    mup = jnp.zeros(N)
    if n["sis"]:
        b = params["sis"]["b"][jnp.clip(li, 0, n["sis"] - 1)]
        lam = jnp.where(code == 0, b / Dm, lam)
    if n["sie"]:
        k = jnp.clip(li, 0, n["sie"] - 1)
        b, q = params["sie"]["b"][k], params["sie"]["q"][k]
        lam = jnp.where(code == 1, 2 * b * q / ((1 + q) * Dm), lam)
    if n["dpie"]:
        k = jnp.clip(li, 0, n["dpie"] - 1)
        rs, b0 = params["dpie"]["rs"][k], params["dpie"]["b0"][k]
        SD = jnp.sqrt(Dm * Dm + rs * rs)
        aD = b0 * (1 - Dm / (SD + rs))
        Sd = jnp.sqrt(d * d + rs * rs)
        lam = jnp.where(code == 2, aD / Dm, lam)
        mup = jnp.where(code == 2, b0 * rs / (Sd * (Sd + rs)), mup)
    lam = lam * (1 - 1e-12)

    def jac_rest(x, cd, l):
        pr = _params_without(params, cd, l)
        return jax.jacfwd(lambda z: defl_B(pr, z[None])[0])(x)

    Jr = jax.vmap(jac_rest)(g, code, li)  # (N,2,2) d alpha_rest / d x
    B0 = jnp.eye(2)[None] - ratio * Jr
    asym = jnp.abs(B0[:, 0, 1] - B0[:, 1, 0])
    b11, b22, b12 = B0[:, 0, 0], B0[:, 1, 1], 0.5 * (B0[:, 0, 1] + B0[:, 1, 0])
    Mr = bounds.M_ball(params, g, rho, excl=sel["excl"])
    delta = ratio * (Mr * rho + mup) + asym + 1e-8
    a_ = 0.5 * (b11 + b22)
    h = jnp.sqrt((0.5 * (b11 - b22)) ** 2 + b12**2)
    e1, e2 = a_ - h, a_ + h
    distz = jnp.where(dist > 0, dist, 1.0)
    n0 = (g - cf) / distz[:, None]
    q0 = b11 * n0[:, 0] ** 2 + 2 * b12 * n0[:, 0] * n0[:, 1] + b22 * n0[:, 1] ** 2
    w = jnp.where(rho < dist, jnp.arcsin(jnp.clip(rho / distz, 0.0, 1.0)), 0.5 * np.pi)
    dir_lo = jnp.where(dist > 0, jnp.abs(q0) - 2 * h * w, -jnp.inf)
    eig_lo = jnp.where(e1 * e2 > 0, jnp.minimum(jnp.abs(e1), jnp.abs(e2)), 0.0)
    Nlo = jnp.maximum(dir_lo, eig_lo) - delta
    normB0 = jnp.maximum(jnp.abs(e1), jnp.abs(e2))
    detB_hi = jnp.abs(b11 * b22 - b12 * b12) + 2 * normB0 * delta + delta * delta
    Dlo = ratio * lam * Nlo - detB_hi
    faint = sel["ok"] & jnp.isfinite(Dlo) & (Nlo > 0) & (mu_min * Dlo > 1.0)
    if return_parts:
        return faint, {
            "Dlo": Dlo,
            "Nlo": Nlo,
            "delta": delta,
            "lam": lam,
            "code": code,
            "dist": dist,
            "rho": rho,
        }
    return faint


# ============================================================================ phase 6: cored pieces (2026-11-30)
def core_setup(params):
    """Cored candidates for the phase-6 tests: elliptical-dPIE pieces with amp > 0 (the small-core piece +|K| PIE(min
    core) of a cored elliptical dPIE; code 0, index within "pie") and cored spherical dPIEs (ra > 0; code 1, index
    within "dpie"). Other entries get an infinite placeholder centre (never selected). None if the model has none."""
    cs_, codes, lis = [], [], []
    p = params.get("pie")
    if p is not None and p["amp"].shape[0]:
        cs_.append(jnp.where((p["amp"] > 0)[:, None], p["c"], jnp.inf))
        codes += [0] * p["amp"].shape[0]
        lis += list(range(p["amp"].shape[0]))
    p = params["dpie"]
    if p["b0"].shape[0]:
        cs_.append(jnp.where((p["ra"] > 0)[:, None], p["c"], jnp.inf))
        codes += [1] * p["b0"].shape[0]
        lis += list(range(p["b0"].shape[0]))
    if not codes:
        return None
    return {
        "C": jnp.concatenate(cs_),
        "code": jnp.asarray(np.array(codes)),
        "li": jnp.asarray(np.array(lis)),
        "n_pie": 0 if params.get("pie") is None else params["pie"]["amp"].shape[0],
        "n_dpie": params["dpie"]["b0"].shape[0],
    }


def core_select(core, g):
    d = jnp.sqrt(((g[:, None, :] - core["C"][None]) ** 2).sum(-1))
    d = jnp.where(jnp.isfinite(d), d, jnp.inf)
    j = jnp.argmin(d, axis=1)
    code, li = core["code"][j], core["li"][j]
    excl = {"pie": jnp.where(code == 0, li, -1), "dpie": jnp.where(code == 1, li, -1)}
    return {
        "j": j,
        "code": code,
        "li": li,
        "c": core["C"][j],
        "ok": jnp.isfinite(jnp.min(d, axis=1)),
        "excl": excl,
        "dist": jnp.min(d, axis=1),
    }


def _params_without_core(params, code, li):
    """params with the cored candidate (code 0: pie index li; 1: dpie index li) given amplitude 0 (its term is then
    exactly 0 everywhere)."""
    out = {f: dict(v) for f, v in params.items()}
    p = params.get("pie")
    if p is not None and p["amp"].shape[0]:
        m = (code == 0) & (jnp.arange(p["amp"].shape[0]) == li)
        out["pie"]["amp"] = jnp.where(m, 0.0, p["amp"])
    p = params["dpie"]
    if p["b0"].shape[0]:
        m = (code == 1) & (jnp.arange(p["b0"].shape[0]) == li)
        out["dpie"]["b0"] = jnp.where(m, 0.0, p["b0"])
    return out


def _core_piece(params, sel):
    """Per cell: core c, amplitude |amp| (>= 0), axis ratio q, angle, and for dPIE the larger core c2 (pie: inf)."""
    code, li = sel["code"], sel["li"]
    N = code.shape[0]
    c1, amp, q, phi, c2 = jnp.ones(N), jnp.zeros(N), jnp.ones(N), jnp.zeros(N), jnp.full(N, jnp.inf)
    p = params.get("pie")
    if p is not None and p["amp"].shape[0]:
        k = jnp.clip(li, 0, p["amp"].shape[0] - 1)
        m = code == 0
        c1 = jnp.where(m, p["core"][k], c1)
        amp = jnp.where(m, jnp.abs(p["amp"][k]), amp)
        q = jnp.where(m, p["q"][k], q)
        phi = jnp.where(m, p["phi"][k], phi)
    p = params["dpie"]
    if p["b0"].shape[0]:
        k = jnp.clip(li, 0, p["b0"].shape[0] - 1)
        m = code == 1
        ra, rs, b0 = p["ra"][k], p["rs"][k], p["b0"][k]
        Kabs = jnp.abs(b0 * rs / jnp.where(rs == ra, 1.0, rs - ra))
        c1 = jnp.where(m, jnp.minimum(ra, rs), c1)
        c2 = jnp.where(m, jnp.maximum(ra, rs), c2)
        amp = jnp.where(m, Kabs, amp)
    return c1, amp, q, phi, c2


def faint_core_cells(params, bounds, core, lammin, g, rho, ratio, mu_min, return_parts=False):
    """(N,) bool: the disc B(g, rho) (it contains the cell) is PROVEN to hold no point x of the exact model with
    |mu(x)| >= mu_min, using the cored candidate p nearest to g (phase 6, 2026-11-30).

    Statement. Let p be the cored piece (elliptical small-core piece +|amp| PIE(c), or a cored spherical dPIE
    |K| [PIE(c1) - PIE(c2)], c1 = min(ra, rs) < c2) nearest to g, centre c_p, D = |g - c_p| + rho. Then
    1. D alpha_p(x) is symmetric (a Hessian) and lambda_min(D alpha_p(x)) >= lam_lo for every x with |x - c_p| <= D:
         PIE piece      lam_lo = |amp| g(q, D / c) / c   (g: the tabulated inf over the disc, pie_lammin.py);
         spherical dPIE eigenvalues a'(r) = |K| [c1 / (S1 (S1 + c1)) - c2 / (S2 (S2 + c2))] (radial) and
                        a(r) / r = |K| [1 / (S1 + c1) - 1 / (S2 + c2)] (tangential), S_i = sqrt(r^2 + c_i^2); every term
                        decreases with r and c1 / (S1 (S1 + c1)) <= 1 / (S1 + c1), so both are
                        >= lam_lo = |K| [c1 / (S1(D) (S1(D) + c1)) - 1 / (2 c2)].
    2. A(x) = I - r D alpha(x) = B(x) - r D alpha_p(x), B(x) = I - r D alpha_rest(x). Weyl's inequality for singular
       values: sigma_min(A) >= sigma_min(r D alpha_p) - ||B(x)|| >= r lam_lo - ||B(x)|| (if lam_lo > 0).
    3. ||B(x)|| <= ||B0|| + delta, B0 = I - r D alpha_rest(g) (autodiff of the backend-B formulas of every other
       entry; the same assumption as the zero-core faint class: exact to well within 1e-8), delta = r M_rest rho +
       1e-8, M_rest = sum_{q != p} M_up_q(|g - c_q| - rho) (Lipschitz constant of D alpha_q on the disc).
    4. |det A(x)| = sigma_max sigma_min >= sigma_min^2 >= sig^2, sig = r lam_lo - ||B0|| - delta.
    Faint iff sig > 0 and mu_min sig^2 > 1: then |mu(x)| = 1 / |det A(x)| < mu_min at every point of the disc.
    mu_min = 0 gives all False."""
    sel = core_select(core, g)
    cf = jnp.where(jnp.isfinite(sel["c"]), sel["c"], 0.0)
    dist = jnp.sqrt(((g - cf) ** 2).sum(-1))
    D = dist + rho
    c1, amp, q, phi, c2 = _core_piece(params, sel)
    lam_pie = amp * lammin(q, D / c1) / c1
    S1 = jnp.sqrt(D * D + c1 * c1)
    lam_dp = amp * (c1 / (S1 * (S1 + c1)) - 1.0 / (2.0 * jnp.where(jnp.isfinite(c2), c2, 1.0)))
    lam = jnp.where(sel["code"] == 0, lam_pie, lam_dp) * (1 - 1e-12)

    def jac_rest(x, cd, l):
        pr = _params_without_core(params, cd, l)
        return jax.jacfwd(lambda z: defl_B(pr, z[None])[0])(x)

    Jr = jax.vmap(jac_rest)(g, sel["code"], sel["li"])
    B0 = jnp.eye(2)[None] - ratio * Jr
    BtB = jnp.einsum("nki,nkj->nij", B0, B0)
    tr_, dt_ = (
        BtB[:, 0, 0] + BtB[:, 1, 1],
        BtB[:, 0, 0] * BtB[:, 1, 1] - BtB[:, 0, 1] * BtB[:, 1, 0],
    )
    normB0 = jnp.sqrt(0.5 * (tr_ + jnp.sqrt(jnp.maximum(tr_ * tr_ - 4 * dt_, 0.0)))) * (1 + 1e-12)
    Mr = bounds.M_ball(params, g, rho, excl=sel["excl"])
    delta = ratio * Mr * rho + 1e-8
    sig = ratio * lam - normB0 - delta
    faint = sel["ok"] & jnp.isfinite(sig) & (lam > 0) & (sig > 0) & (mu_min * sig * sig > 1.0)
    if return_parts:
        return faint, {
            "sig": sig,
            "lam": lam,
            "normB0": normB0,
            "delta": delta,
            "code": sel["code"],
            "dist": dist,
        }
    return faint


def core_cut_exclude(params, bounds, bdata, core, V, T, s, beta, ratio, dfp):
    """(N,) bool: cell PROVEN to hold no root of the exact model, by the cored candidate p nearest to it (phase 6).

    A root x satisfies beta = f_rest(x) - r alpha_p(x). As in cut_exclude, f_rest over the cell lies within eps_rest =
    r (sum_{q != p} eps_q + noise_q) + delta_fp + rounding of the linear interpolant of F_i = T_i + r alpha_p(v_i). So
    r |alpha_p(x)| = |f_rest(x) - beta| in [dist(beta, F) - eps_rest, max_i |F_i - beta| + eps_rest], and the cell is
    excluded if that interval misses r [lo, hi], with |alpha_p| in [lo, hi] on the cell (d = |g - c| - R, D = |g - c| + R):
      PIE piece        lo = 0, hi = |amp| min(C_A(q), l(q, 0) D / c)  (the closed-form C0 bound of pie_elliptical);
      spherical dPIE   |alpha| = |K| [r / (S1 + c1) - r / (S2 + c2)], both terms increasing in r:
                       lo = |K| [d / (S1(d) + c1) - D / (S2(D) + c2)], hi = |K| [D / (S1(D) + c1) - d / (S2(d) + c2)]."""
    g = V.mean(1)
    R = s / SQRT3
    sel = core_select(core, g)
    cf = jnp.where(jnp.isfinite(sel["c"]), sel["c"], 0.0)
    dist = jnp.sqrt(((g - cf) ** 2).sum(-1))
    d, D = jnp.maximum(dist - R, 0.0), dist + R
    c1, amp, q, phi, c2 = _core_piece(params, sel)
    code, li = sel["code"], sel["li"]
    # implemented alpha_p at the vertices (single entry)
    N = g.shape[0]
    Vf = V.reshape(-1, 2)
    alpha = jnp.zeros((N, 3, 2))
    p = params.get("pie")
    if p is not None and p["amp"].shape[0]:
        import pie_elliptical as PE

        k = jnp.clip(li, 0, p["amp"].shape[0] - 1)
        dy, dx = V[..., 0] - p["c"][k][:, None, 0], V[..., 1] - p["c"][k][:, None, 1]
        ph = jnp.deg2rad(p["phi"][k])[:, None]
        cs, sn = jnp.cos(ph), jnp.sin(ph)
        ay, ax = PE.pie_frame(
            -sn * dx + cs * dy,
            cs * dx + sn * dy,
            p["q"][k][:, None],
            p["core"][k][:, None],
            p["amp"][k][:, None],
        )
        a_p = jnp.stack([sn * ax + cs * ay, cs * ax - sn * ay], -1)
        alpha = jnp.where((code == 0)[:, None, None], a_p, alpha)
    pd = params["dpie"]
    if pd["b0"].shape[0]:
        k = jnp.clip(li, 0, pd["b0"].shape[0] - 1)
        sub = {"c": pd["c"][k], "ra": pd["ra"][k], "rs": pd["rs"][k], "b0": pd["b0"][k]}
        dy, dx = V[..., 0] - sub["c"][:, None, 0], V[..., 1] - sub["c"][:, None, 1]
        ra, rs, b0 = sub["ra"][:, None], sub["rs"][:, None], sub["b0"][:, None]
        r2 = dy * dy + dx * dx
        Sa, Ss = jnp.sqrt(r2 + ra * ra), jnp.sqrt(r2 + rs * rs)
        dS = (rs * rs - ra * ra) / (Ss + Sa)
        Kd = b0 * rs / jnp.where(rs == ra, 1.0, rs - ra)
        f = Kd * (dS + (rs - ra)) / ((Sa + ra) * (Ss + rs))
        a_d = jnp.stack([f * dy, f * dx], -1)
        alpha = jnp.where((code == 1)[:, None, None], a_d, alpha)
    # |alpha_p| range on the cell
    hi = jnp.zeros(N)
    lo = jnp.zeros(N)
    if p is not None and p["amp"].shape[0]:
        k = jnp.clip(li, 0, p["amp"].shape[0] - 1)
        ca = bounds.pie.sie_CA_fn(p["q"][k]) * jnp.abs(p["amp"][k])
        iq = bounds.pie._iq(p["q"][k])
        l0u = jnp.asarray(bounds.pie.l_np)[iq, 0] * jnp.abs(p["amp"][k]) / p["core"][k]
        hi_p = jnp.minimum(ca, l0u * D)
        hi_p = jnp.where(bounds.pie._bad(p["q"][k]), jnp.inf, hi_p)
        hi = jnp.where(code == 0, hi_p, hi)
    if pd["b0"].shape[0]:
        S1d, S1D = jnp.sqrt(d * d + c1 * c1), jnp.sqrt(D * D + c1 * c1)
        c2f = jnp.where(jnp.isfinite(c2), c2, 1.0)
        S2d, S2D = jnp.sqrt(d * d + c2f * c2f), jnp.sqrt(D * D + c2f * c2f)
        lo_d = jnp.maximum(amp * (d / (S1d + c1) - D / (S2D + c2f)), 0.0) * (1 - 1e-9)
        hi_d = amp * (D / (S1D + c1) - d / (S2d + c2f)) * (1 + 1e-9)
        hi = jnp.where(code == 1, hi_d, hi)
        lo = jnp.where(code == 1, lo_d, lo)
    tot_r, nz_r = bounds.eps_parts(params, bdata, g, V, s, excl=sel["excl"])[2:]
    F = T + ratio * alpha
    mag = lambda u: jnp.sqrt((u**2).sum(-1))
    rnd = 4 * EPS * jnp.max(mag(V) + mag(T) + ratio * mag(alpha), axis=1)
    eps_r = ratio * (tot_r + nz_r) + dfp + rnd
    fin = (
        jnp.all(jnp.isfinite(F.reshape(N, -1)), 1)
        & jnp.isfinite(eps_r)
        & sel["ok"]
        & jnp.isfinite(hi)
    )
    Fs = jnp.where(jnp.isfinite(F), F, 0.0)
    dmin = tri_distance(Fs, beta)
    dmax = mag(Fs - beta[None, None]).max(1)
    ex = (dmin - eps_r > ratio * hi) | (dmax + eps_r < ratio * lo)
    return fin & ex


# ============================================================================ solver
# ============================================================================ phase 7: slots by scale (part C)
_SLOTS_128 = dict(K=128, K_newton=32, cut_C=128, cut_Cr=256, faint_C=128)
_SLOTS_512 = dict(K=512, K_newton=64, cut_C=512, cut_Cr=1024, faint_C=512)
E_SMALL = 45  # elliptical dPIEs (halos + members) up to which a cluster gets 128 slots


def slot_rule_p7(scale, n_profiles, structure):
    """Phase-7 default slots (frozen 2026-11-30, chosen on the tuning sets only; results/phase7_summary.md):
    galaxy scale (start scale < 1") -> 128 slots; cluster scale with at most E_SMALL elliptical dPIEs -> 128; more -> 512
    (Newton 32 / 64, cut slots K / 2K, faint slots K). Criterion: the smallest of 128 / 256 / 512 with no search overflow on
    any tuning problem of the class."""
    E = int(structure.get("n_edpie") or 0)
    if scale < 1.0 or E <= E_SMALL:
        return dict(_SLOTS_128)
    return dict(_SLOTS_512)


def slot_rule_p7_fallback(scale, n_profiles, structure):
    """Fallback of slot_rule_p7 (use with s_stop / 4): every slot count doubled (512 -> 1024 search slots)."""
    d = slot_rule_p7(scale, n_profiles, structure)
    return {k: (2 * v if k != "K_newton" else 64) for k, v in d.items()} | (
        {"cut_C": 512} if d["K"] == 512 else {}
    )


SLOT_RULES = {"R7": slot_rule_p7, "R7B": slot_rule_p7_fallback}


class CertifiedJax:
    def __init__(
        self,
        field_,
        scale,
        s_stop=0.001,
        K=512,
        backend="B",
        bound_mode="jax",
        n_newton=12,
        mu_threshold=0.1,
        tables=None,
        record_levels=False,
        cut_keep=False,
        cut_finish=False,
        K_newton=None,
        ball_test=True,
        cut_C=None,
        cut_Cr=None,
        cut_near=None,
        sie_refine=None,
        mu_faint=0.0,
        faint_test=False,
        centre_workarounds=False,
        phase5=True,
        faint_keep=False,
        faint_core=False,
        core_cut=False,
        faint_C=None,
        pair_c0=False,
        member_cut_cored=False,
        cut_overflow_flags=True,
        slot_rule=None,
        repair_polar=None,
    ):
        """cut_keep: the singular-centre cut test discards proven-empty triangles inside the keep rule (every
        level); cut_finish: it only removes proven-empty final cells from the finish (n_unresolved).
        K_newton: Newton runs on this many slots (the final cells that are neither excluded nor ... ranked
        by dist / eps); more than K_newton such cells raises the overflow flag. Default K.
        ball_test: True (default, since 2026-11-29 00:45) = a final cell is resolved only if the ball test
        certifies it unique-or-empty. False = the pre-fix finish (resolved when Newton converged within 2
        sides), kept ONLY to time what the ball test costs; it is not a certificate (it lost
        galaxy_subhalo/src017 silently).

        Phase 3 (2026-11-29):
        cut_C: None = the cut test on every cell (phase 2). An int C = the radial tests only on the kept cells
          (at most cut_Cr, default K, in static slots) and the SIE directional test only on the kept SIE-coded
          cells the radial pre-test did not exclude, at most C of them (see _cut); a limit reached sets
          ``cut_overflow``, folded into ``overflow``. cut_near (default None): optionally
          restrict those candidates to centroids within R + cut_near s of the SIE centre (NumPy rule: 4).
        sie_refine: None = the 720-sample SIE curve test; m = the hierarchical evaluation (cut_exclude docstring).
        mu_faint / faint_test: the "proven faint" class (see _faint_cells).

        Phase 4 (2026-11-29): centre_workarounds False (default) = the solver for PyAutoGalaxy bf4d9552 (no SIE
        regulariser, 0 deflection at a zero-core centre, centre-free noise terms; see CENTRE_WORKAROUNDS). True =
        the phase-1/2/3 behaviour, bit for bit (config token ``wa``); use it to reproduce phase-3 results."""
        self.centre_workarounds = bool(centre_workarounds)
        # Phase 5 (2026-11-30, review findings 1 and 9): phase5=True (default) = step-0 lattice over the padded field (covers
        # the field box, asserted here), returned images restricted to the field box (the contract), unresolved cells
        # counted only if they meet the box, and an uncertified Newton point within 1e-12" (relative) of a zero-core
        # centre is never returned and always flags. phase5=False = the phase-4 lattice and finish, bit for bit (token
        # ``ol``). The traced domain flag (``refused``) and |K| are on in both (identical results in the valid domain).
        self.phase5 = bool(phase5)
        # Phase 6 (2026-11-30), all off by default (phase-5 behaviour):
        #   faint_keep (token fk): a kept cell PROVEN faint (every point |mu| < mu_faint) is discarded in the keep rule at
        #     every level (zero-core class of phase 3, plus the core class if faint_core). Needs 0 < mu_faint <=
        #     mu_threshold; with mu_faint = 0 it does nothing. Tested on at most faint_C kept cells per level (token fsN;
        #     default 4K), those nearest a candidate centre; untested cells stay kept (sound, no flag).
        #   faint_core (token fc): the proven-faint class also uses the cored candidates (faint_core_cells), in the finish
        #     and, with faint_keep, in the keep rule.
        #   core_cut (token kc): the radial emptiness test for cored candidates (core_cut_exclude) in the keep rule, on the
        #     same slots.
        self.faint_keep, self.faint_core, self.core_cut = (
            bool(faint_keep),
            bool(faint_core),
            bool(core_cut),
        )
        self.faint_C = int(faint_C) if faint_C else None
        if self.faint_keep:
            assert float(mu_faint) <= float(mu_threshold), (
                "faint discard needs mu_faint <= mu_threshold (the contract)"
            )
        self._lammin = None
        self.cut_C = int(cut_C) if cut_C else None
        self.cut_near = None if cut_near is None else float(cut_near)
        self.cut_Cr = int(cut_Cr) if cut_Cr else None
        self.sie_refine = int(sie_refine) if sie_refine else None
        self.mu_faint = float(mu_faint)
        self.faint_test = bool(faint_test)
        self.ball_test = bool(ball_test)
        self.cut_keep, self.cut_finish = bool(cut_keep), bool(cut_finish)
        self.K_newton = int(K_newton) if K_newton else int(K)
        assert self.K_newton <= int(K)
        self.field = field_
        self.scale, self.s_stop, self.K, self.backend = float(scale), float(s_stop), int(K), backend
        self.bound_mode, self.n_newton, self.mu_threshold = (
            bound_mode,
            int(n_newton),
            float(mu_threshold),
        )
        self.n_levels = int(math.ceil(math.log2(self.scale / self.s_stop))) + 1
        verts, idx, V0, side0 = lattice(field_, self.scale, pad=self.phase5)
        self.coverage_points = assert_covers(V0, field_) if self.phase5 else 0
        self.verts_np, self.idx_np, self.V0_np, self.side0 = verts, idx, V0, side0
        self.sides = side0 / 2.0 ** np.arange(self.n_levels)
        self.half = (
            float(field_["size"]) / 2
            + abs(float(field_["origin"][0]))
            + abs(float(field_["origin"][1]))
            + 2 * self.scale
        )
        self.tables = tables if tables is not None else build_tables()
        self.bounds = Bounds(self.tables, mode=bound_mode, repaired=(backend == "B"))
        self.bounds.pair_c0 = bool(pair_c0)  # phase 6 (token pc)
        # phase 6 (token mc): member-centre (SIE-curve) test also for the small-core piece of cored elliptical dPIEs
        self.member_cut_cored = bool(member_cut_cored)
        # phase 6b (token co): a full cut-test slot set no longer raises the flag. Sound: a cell the cut test did not get to
        # stays kept (it is never discarded untested), so it either fits the K search slots or raises search overflow.
        self.cut_overflow_flags = bool(cut_overflow_flags)
        self._delta = None
        # phase 7 (2026-11-30): slot_rule = None (default: the K, K_newton, cut_C, cut_Cr, faint_C given here for every
        # model) or a callable (scale, n_profiles, structure) -> dict with any of those keys (structure = {"n_mass": number
        # of mass profiles, "n_edpie": number of elliptical dPIEs}), applied at trace time from the static structure of the
        # model (a model structure is traced once anyway, so slots by scale cost no extra compile).
        # The constructor values are kept as the fallback for keys the rule does not set.
        self.slot_rule = slot_rule
        # phase 7 (2026-11-30, part B): repair_polar = None (default, phase-6 finish) or (U, n_rho, n_phi, n_iter): in up to
        # U final cells that are uncertified (ball test failed), not proven faint, and within 2 cell sides of a zero-core
        # centre c, run extra Newton searches in (log rho, phi) about c from n_rho x n_phi starts (rho geometric in
        # [1e-4, 2] cell sides), n_iter steps; a converged end point (the finish's test: |F| < 1e-8", step < 1e-7") within
        # 2 s_stop of the cell centroid, not within 1e-8" of a zero-core centre and not a duplicate of any root found
        # before is returned as an extra, UNCERTIFIED image ("image_certified" False). Nothing else changes: the first
        # K_newton outputs, every flag and every count are those of the phase-6 finish (token rpU-R-P-N, e.g. rp4-6-8-30).
        self.repair_polar = tuple(int(v) for v in repair_polar) if repair_polar else None
        self._slots0 = dict(
            K=self.K,
            K_newton=self.K_newton,
            cut_C=self.cut_C,
            cut_Cr=self.cut_Cr,
            faint_C=self.faint_C,
        )
        self.call_count = {"defl": 0}
        self.record_levels = bool(record_levels)
        self._solve = jax.jit(self._solve_impl, static_argnums=2)

    # ---------------------------------------------------------------- model construction (Python side)
    def model_from_lensmap(self, lm):
        """Model pytree + static info for a LensMap. Returns (model, info) or (None, info) if refused."""
        import bounds as Bm

        profs_z = Bm.mass_profiles(lm)
        zs = sorted({z for _, z in profs_z})
        profiles = [p for p, _ in profs_z]
        st = structure_of(profiles)
        info = {
            "multi_plane": len(zs) > 1,
            "no_bound": bool(st["refuse"]),
            "refuse_classes": st["refuse"],
            "structure": st,
            "n_profiles": len(profiles),
            "n_mass": len(profiles),
            "n_edpie": sum(1 for p in profiles if type(p).__name__ in EDPIE_CLASSES),
        }
        n_ed = sum(1 for p in profiles if type(p).__name__ in EDPIE_CLASSES)
        if n_ed:  # 2026-11-30: two stacked pieces per elliptical dPIE; backend B only
            info["n_profiles"] = len(profiles) + n_ed
            if self.backend != "B":
                info["no_bound"] = True
                info["refuse_classes"] = list(st["refuse"]) + ["elliptical dPIE (backend A)"]
        if any(type(p).__name__ in NFWE_CLASSES for p in profiles) and self.backend != "B":
            info["no_bound"] = (
                True  # phase 8: the library HK24 is wrong next to its foci; backend B only
            )
            info["refuse_classes"] = list(info["refuse_classes"]) + ["elliptical NFW (backend A)"]
        if info["multi_plane"] or info["no_bound"]:
            return None, info
        ratio, ok, _ = Bm.distance_ratio(lm, profs_z)
        info["ratio_ref"], info["ratio_inconsistent"] = float(ratio), not ok
        if not ok:
            return None, info
        bdata = np_bound_data(profiles) if self.bound_mode == "np" else {}
        if self.backend == "A":
            from autolens.jax import register_tracer_classes

            register_tracer_classes(lm.raw_tracer)
            # numeric leaves are the model argument; the treedef and non-numeric leaves (e.g. string ids of a
            # JSON-loaded tracer) are static, so thousands of models of one structure share one compilation
            leaves, tdef = jax.tree_util.tree_flatten(lm.raw_tracer)
            num, static = [], []
            for i, l in enumerate(leaves):
                if isinstance(l, (str, bytes)) or l is None:
                    static.append((i, l))
                else:
                    num.append(jnp.asarray(l))
            model = {"tleaves": num, "bdata": bdata}
            info["tdef"], info["tstatic"], info["n_leaves"] = tdef, tuple(static), len(leaves)
            info["plane_ref"] = int(lm.plane_index)
            info["z_ref"] = float(lm.source_redshift)
        else:
            model = {"params": params_from_profiles(profiles, xp=np), "bdata": bdata}
            model["params"] = jax.tree_util.tree_map(jnp.asarray, model["params"])
        return model, info

    def ref_of(self, info):
        """Static part of a model: (plane index, redshift, distance ratio of the reference plane, n_profiles)."""
        if self.backend == "A":
            return (
                info["plane_ref"],
                info["z_ref"],
                info["ratio_ref"],
                info["n_profiles"],
                info["tdef"],
                info["tstatic"],
                info["n_leaves"],
            )
        # phase 7: the static structure the slot rule may use (backend B leaves ref[5] otherwise unused)
        return (
            None,
            None,
            1.0,
            info["n_profiles"],
            None,
            (("n_mass", info.get("n_mass")), ("n_edpie", info.get("n_edpie")))
            if self.slot_rule is not None
            else (),
            0,
        )

    def tracer_of(self, model):
        st = dict(self._tstatic)
        it = iter(model["tleaves"])
        leaves = [st[i] if i in st else next(it) for i in range(self._n_leaves)]
        return jax.tree_util.tree_unflatten(self._tdef, leaves)

    # ---------------------------------------------------------------- deflection (unit: profile units)
    def _params(self, model):
        if self.backend == "A":
            return params_from_profiles(
                mass_profiles_of(self.tracer_of(model), self.z_ref + 1e-9), xp=jnp
            )
        return model["params"]

    def defl(self, model, X):
        self.call_count["defl"] += 1
        if self.backend == "A":
            import autoarray as aa

            g = aa.Grid2DIrregular(values=X)
            d = self.tracer_of(model).deflections_between_planes_from(
                grid=g, plane_i=0, plane_j=self.plane_ref, xp=jnp
            )
            d = d.array if hasattr(d, "array") else d
            return jnp.asarray(d) / self.ratio_ref
        return defl_B(model["params"], X)

    # ---------------------------------------------------------------- cut test, optionally compacted
    def _cut(self, params, sing, sel, V, T, g, s, beta, ratio, dfp, tr, nr, keep):
        """(cut (M,) bool, cut_overflow bool, n_candidates int) for cells V/T (M,3,2) with keep mask (M,).

        cut_C None: the test on every cell (phase 2). cut_C = C (phase 3), two compactions:
        1. the kept cells (at most C_r = cut_Cr, default K) are gathered into C_r static slots and get the radial
           tests (SIS, zero-core dPIE, and for SIE-coded cells the radial pre-test, see cut_exclude skip_sie);
        2. of those, the SIE-coded cells not yet excluded (at most C, nearest to their centre first) are gathered
           into C slots for the directional SIE test.
        Results are scattered back. More than C_r kept cells or more than C SIE candidates sets cut_overflow
        (the untested cells stay kept, which is sound; the flag is folded into ``overflow``). Identical to the
        phase-2 test whenever neither limit is reached (and, with cut_near set, no SIE candidate lies beyond
        R + cut_near s; default: no distance restriction)."""
        if self.cut_C is None:
            cut = (
                cut_exclude(
                    params,
                    sing,
                    sel,
                    V,
                    T,
                    g,
                    s,
                    beta,
                    ratio,
                    dfp,
                    tr,
                    nr,
                    sie_refine=self.sie_refine,
                )
                & keep
            )
            return cut, jnp.zeros((), bool), keep.sum()
        M = keep.shape[0]
        Cr = min(self.cut_Cr or self.K, M)
        vr, ir = lax.top_k(jnp.where(keep, 0.0, -jnp.inf), Cr)
        vR = jnp.isfinite(vr)
        gat = lambda d_, ix: {k_: v_[ix] for k_, v_ in d_.items() if k_ != "excl"}
        selR = gat(sel, ir)
        VR, TR, gR, trR, nrR = V[ir], T[ir], g[ir], tr[ir], nr[ir]
        cutR = (
            cut_exclude(
                params, sing, selR, VR, TR, gR, s, beta, ratio, dfp, trR, nrR, skip_sie=True
            )
            & vR
        )
        ovf = keep.sum() > Cr
        n_cand = keep.sum()
        if sing["n"]["sie"] or sing["n"].get("pie3"):
            C = min(self.cut_C, Cr)
            cf = jnp.where(jnp.isfinite(selR["c"]), selR["c"], 0.0)
            dist = jnp.sqrt(((gR - cf) ** 2).sum(-1))
            cand = vR & selR["ok"] & ((selR["code"] == 1) | (selR["code"] == 3)) & ~cutR
            if self.cut_near is not None and self.cut_near >= 0:
                cand = cand & (dist <= (s / SQRT3) * (1 + 1e-9) + self.cut_near * s)
            vals, ic = lax.top_k(-jnp.where(cand, dist, jnp.inf), C)
            vC = jnp.isfinite(vals)
            cutC = (
                cut_exclude(
                    params,
                    sing,
                    gat(selR, ic),
                    VR[ic],
                    TR[ic],
                    gR[ic],
                    s,
                    beta,
                    ratio,
                    dfp,
                    trR[ic],
                    nrR[ic],
                    sie_refine=self.sie_refine,
                )
                & vC
            )
            cutR = cutR | jnp.zeros((Cr,), bool).at[ic].max(cutC)
            ovf = ovf | (cand.sum() > C)
            n_cand = cand.sum()
        cut = jnp.zeros((M,), bool).at[ir].max(cutR)
        return cut & keep, ovf, n_cand

    # ---------------------------------------------------------------- phase 6: faint discard / core cut in the keep rule
    @property
    def delta_fn(self):
        if self._delta is None:
            import pie_lammin as PL

            self._delta = PL.Delta(PL.build_delta())
        return self._delta

    @property
    def lammin(self):
        if self._lammin is None:
            import pie_lammin as PL

            self._lammin = PL.LamMin(PL.build())
        return self._lammin

    def _keep6(self, params, bdata, sing, core, V, T, s, beta, ratio, dfp, keep):
        """Phase 6: (discard (M,) bool, n_core_cut, n_faint) for cells V/T with keep mask (M,): at most faint_C kept cells
        nearest a candidate centre (zero-core or cored) are gathered; on them the core cut (core_cut) and the faint
        classes (faint_keep: zero-core rank-one class, + core class if faint_core) run; discard = proven empty or proven
        faint. Untested cells are not discarded."""
        M = keep.shape[0]
        Cf = min(self.faint_C or 4 * self.K, M)
        g = V.mean(1)
        R = s / SQRT3
        cand_d = jnp.full((M,), jnp.inf)
        if core is not None:
            cand_d = jnp.minimum(cand_d, core_select(core, g)["dist"])
        if sing is not None:
            ds = jnp.sqrt(((g[:, None, :] - sing["C"][None]) ** 2).sum(-1))
            cand_d = jnp.minimum(cand_d, jnp.where(jnp.isfinite(ds), ds, jnp.inf).min(1))
        pr = jnp.where(keep & jnp.isfinite(cand_d), -(cand_d - R), -jnp.inf)
        vals, ix = lax.top_k(pr, Cf)
        vF = jnp.isfinite(vals)
        Vg, Tg = V[ix], T[ix]
        gg = Vg.mean(1)
        rho = jnp.sqrt(((Vg - gg[:, None]) ** 2).sum(-1)).max(1)
        disc = jnp.zeros((Cf,), bool)
        ncut = jnp.int32(0)
        if self.core_cut and core is not None:
            cc = (
                core_cut_exclude(params, self.bounds, bdata, core, Vg, Tg, s, beta, ratio, dfp) & vF
            )
            disc = disc | cc
            ncut = cc.sum()
        nf = jnp.int32(0)
        if self.faint_keep and self.mu_faint > 0:
            fz = jnp.zeros((Cf,), bool)
            if sing is not None:
                fz = fz | faint_cells(params, self.bounds, sing, Vg, ratio, self.mu_faint)
            if self.faint_core and core is not None:
                fz = fz | faint_core_cells(
                    params, self.bounds, core, self.lammin, gg, rho, ratio, self.mu_faint
                )
            fz = fz & vF & ~disc
            disc = disc | fz
            nf = fz.sum()
        out = jnp.zeros((M,), bool).at[ix].max(disc & vF)
        return out & keep, ncut, nf

    # ---------------------------------------------------------------- the solve
    def solve(self, model, src, info):
        return self._solve(model, src, self.ref_of(info))

    def _solve_impl(self, model, src, ref):
        (
            self.plane_ref,
            self.z_ref,
            self.ratio_ref,
            self.n_profiles,
            self._tdef,
            self._tstatic,
            self._n_leaves,
        ) = ref
        set_centre_workarounds(self.centre_workarounds)  # trace-time switch (phase 4)
        if self.slot_rule is not None:  # phase 7: slots by scale / profile count
            stc = dict(self._tstatic) if self.backend == "B" else {}
            if stc.get("n_edpie") is None:
                raise ValueError(
                    "slot_rule needs info['n_edpie'] (use model_from_lensmap or add it to info)"
                )
            sl = dict(self._slots0) | dict(self.slot_rule(self.scale, self.n_profiles, stc))
            self.K, self.K_newton = int(sl["K"]), int(min(sl["K_newton"] or sl["K"], sl["K"]))
            self.cut_C, self.cut_Cr, self.faint_C = sl["cut_C"], sl["cut_Cr"], sl["faint_C"]
        K, bnd = self.K, self.bounds
        m0 = jax.tree_util.tree_map(lax.stop_gradient, model)
        params = self._params(m0)
        bdata = m0["bdata"]
        verts = jnp.asarray(self.verts_np)
        idx = jnp.asarray(self.idx_np)
        V0 = jnp.asarray(self.V0_np)
        g0 = V0.mean(1)
        # ---- once per model
        A0 = self.defl(m0, verts)  # (Nv, 2)
        use_cut = (self.cut_keep or self.cut_finish) and self.backend == "B"
        sing = singular_setup(params, bnd, bdata, cored=self.member_cut_cored) if use_cut else None
        if sing is not None and self.member_cut_cored and sing["n"].get("pie3"):
            sing["delta_fn"] = self.delta_fn
        sing_plain = (
            singular_setup(params, bnd, bdata) if (self.member_cut_cored and use_cut) else sing
        )  # faint classes
        if sing is not None:
            sel0 = sing_select(sing, g0)
            tot0, nz0, tr0, nr0 = bnd.eps_parts(
                params, bdata, g0, V0, self.side0, excl=sel0["excl"]
            )
        else:
            tot0, nz0 = bnd.eps_parts(params, bdata, g0, V0, self.side0)
        E0 = tot0 + nz0
        sides = jnp.asarray(self.sides[1:])
        n_prof = self.n_profiles
        p6 = (
            self.faint_keep and self.mu_faint > 0
        ) or self.core_cut  # phase 6: anything in the keep rule
        core = (
            core_setup(params)
            if ((self.faint_core or self.core_cut) and self.backend == "B")
            else None
        )
        p6 = p6 and (core is not None or (sing_plain is not None and self.faint_keep))

        def per_source(beta, ratio):
            dfp = bnd.delta_fp(params, bdata, self.half, ratio, n_prof)
            self._dfp = dfp
            T0 = (verts - ratio * A0)[idx]  # (N0,3,2)
            eps0 = ratio * E0 + dfp
            dist0 = tri_distance(T0, beta)
            fin0 = jnp.all(jnp.isfinite(T0.reshape(T0.shape[0], -1)), 1)
            keep0 = (~fin0) | ~(dist0 > eps0)  # a NaN eps keeps the triangle
            score0 = jnp.where(fin0 & jnp.isfinite(eps0), dist0 / eps0, -1.0)
            if sing is not None:
                cut0, covf0, ncand0 = self._cut(
                    params, sing, sel0, V0, T0, g0, self.side0, beta, ratio, dfp, tr0, nr0, keep0
                )
            else:
                cut0, covf0, ncand0 = jnp.zeros_like(keep0), jnp.zeros((), bool), jnp.int32(0)
            ncut0 = cut0.sum()
            if self.cut_keep:
                keep0 = keep0 & ~cut0
            if p6:
                dsc0, ncc0, nfk0 = self._keep6(
                    params, bdata, sing_plain, core, V0, T0, self.side0, beta, ratio, dfp, keep0
                )
                keep0 = keep0 & ~dsc0
            else:
                ncc0, nfk0 = jnp.int32(0), jnp.int32(0)
            ind, valid, npass, ovf = select_top(keep0, score0, K)
            carry = (
                V0[ind],
                T0[ind],
                valid,
                ovf,
                npass,
                jnp.int32(0),
                score0[ind],
                cut0[ind],
                covf0,
                ncand0,
            )

            def level(carry, s):
                V, T, valid, ovf, npass_max, n_ovf_levels, _, _, covf, ncand_max = carry
                a, b, c = V[:, 0], V[:, 1], V[:, 2]
                mids = jnp.concatenate([(a + b) / 2, (b + c) / 2, (c + a) / 2])  # (3K, 2)
                Tm = mids - ratio * self.defl(m0, mids)
                tab, tbc, tca = Tm[:K], Tm[K : 2 * K], Tm[2 * K :]
                ta, tb, tc = T[:, 0], T[:, 1], T[:, 2]
                mab, mbc, mca = mids[:K], mids[K : 2 * K], mids[2 * K :]
                CV = jnp.concatenate(
                    [
                        jnp.stack(q, 1)
                        for q in ([a, mab, mca], [mab, b, mbc], [mca, mbc, c], [mab, mbc, mca])
                    ]
                )
                CT = jnp.concatenate(
                    [
                        jnp.stack(q, 1)
                        for q in ([ta, tab, tca], [tab, tb, tbc], [tca, tbc, tc], [tab, tbc, tca])
                    ]
                )
                cvalid = jnp.tile(valid, 4)
                gC = CV.mean(1)
                if sing is not None:
                    sel = sing_select(sing, gC)
                    tot, nz, tr, nr = bnd.eps_parts(params, bdata, gC, CV, s, excl=sel["excl"])
                else:
                    tot, nz = bnd.eps_parts(params, bdata, gC, CV, s)
                eps = ratio * (tot + nz) + dfp
                dist = tri_distance(CT, beta)
                fin = jnp.all(jnp.isfinite(CT.reshape(CT.shape[0], -1)), 1)
                keep = cvalid & ((~fin) | ~(dist > eps))
                score = jnp.where(fin & jnp.isfinite(eps), dist / eps, -1.0)
                if sing is not None:
                    cut, co, nc = self._cut(
                        params, sing, sel, CV, CT, gC, s, beta, ratio, dfp, tr, nr, keep
                    )
                else:
                    cut, co, nc = jnp.zeros_like(keep), jnp.zeros((), bool), jnp.int32(0)
                if self.cut_keep:
                    keep = keep & ~cut
                if p6:
                    dsc, ncc, nfk = self._keep6(
                        params, bdata, sing_plain, core, CV, CT, s, beta, ratio, dfp, keep
                    )
                    keep = keep & ~dsc
                else:
                    ncc, nfk = jnp.int32(0), jnp.int32(0)
                ind, v2, npass, o2 = select_top(keep, score, K)
                out = (
                    CV[ind],
                    CT[ind],
                    v2,
                    ovf | o2,
                    jnp.maximum(npass_max, npass),
                    n_ovf_levels + o2.astype(jnp.int32),
                    score[ind],
                    cut[ind],
                    covf | co,
                    jnp.maximum(ncand_max, nc),
                )
                if self.record_levels:
                    return out, (npass, cut.sum(), ncc, nfk, CV[ind].mean(1), v2, CV[ind])
                return out, (npass, cut.sum(), ncc, nfk)

            rec0 = (V0[ind].mean(1), valid, V0[ind])
            carry, ys = lax.scan(level, carry, sides)
            V, T, valid, ovf, npass_max, n_ovf_levels, fscore, fcut, cut_ovf, ncand_max = carry
            extra = {}
            if self.record_levels:
                npass_levels, ncut_levels, ncc_l, nfk_l, cents, cvalid, cV = ys
                extra = {
                    "level_centroids": jnp.concatenate([rec0[0][None], cents]),
                    "level_valid": jnp.concatenate([rec0[1][None], cvalid]),
                    "level_V": jnp.concatenate([rec0[2][None], cV]),
                }
            else:
                npass_levels, ncut_levels, ncc_l, nfk_l = ys
            extra = extra | {
                "n_core_cut_levels": jnp.concatenate(
                    [jnp.asarray(ncc0, jnp.int32)[None], ncc_l.astype(jnp.int32)]
                ),
                "n_faint_keep_levels": jnp.concatenate(
                    [jnp.asarray(nfk0, jnp.int32)[None], nfk_l.astype(jnp.int32)]
                ),
            }
            npass_levels = jnp.concatenate([npass[None], npass_levels])
            ncut_levels = jnp.concatenate([ncut0[None], ncut_levels])
            # cells the finish must resolve: valid and not proven empty
            need = valid & ~(fcut if (self.cut_finish or self.cut_keep) else jnp.zeros_like(valid))
            n_need = need.sum()
            indn, vn, _, novf = select_top(need, fscore, self.K_newton)
            fin_out = self._finish(model, m0, beta, ratio, V[indn], vn)
            return (
                fin_out
                | extra
                | {
                    "overflow": ovf
                    | novf
                    | (cut_ovf if self.cut_overflow_flags else jnp.zeros((), bool)),
                    "newton_overflow": novf,
                    "search_overflow": ovf,
                    "cut_overflow": cut_ovf,
                    "n_cut_cand_max": ncand_max,
                    "n_kept_final": valid.sum(),
                    "n_need_newton": n_need,
                    "n_cut_final": (valid & fcut).sum(),
                    "n_pass_levels": npass_levels,
                    "n_cut_levels": ncut_levels,
                    "n_pass_max": npass_max,
                    "n_overflow_levels": n_ovf_levels,
                    "final_V": V,
                    "final_valid": valid,
                    "final_cut": valid & fcut,
                }
            )

        out = jax.vmap(per_source)(src["beta"], src["ratio"])
        out["slots_K"] = jnp.full(
            out["overflow"].shape, K, jnp.int32
        )  # phase 7: the slot count used
        refused = ~domain_ok(params)  # phase 5: traced domain predicate (finding 2)
        out["refused"] = jnp.broadcast_to(refused, out["overflow"].shape)
        return out

    def _noise_pt(self, ratio):
        """Bound on |F_implemented - F_exact| at a point away from singular centres: delta_fp + r x (number of
        profiles) x NOISE_CAP (backend B: dPIE / NFW noise capped at NOISE_CAP, SIS / SIE / shear far smaller)."""
        return self._dfp + ratio * self.n_profiles * NOISE_CAP

    def _finish(self, model, m0, beta, ratio, V, valid):
        K, s_stop = V.shape[0], float(self.sides[-1])
        max_step = 2.0 * max(s_stop, 1e-4)
        cent = V.mean(1)

        def F(x, m):
            return x - ratio * self.defl(m, x[None])[0] - beta

        def jac_and_val(x, m):
            return jax.jacfwd(lambda z: (lambda v: (v, v))(F(z, m)), has_aux=True)(x)

        def newton(x0):
            def body(_, x):
                J, r = jac_and_val(x, m0)
                det = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
                det = jnp.where(det == 0, 1e-300, det)
                dx = -jnp.stack(
                    [
                        (J[1, 1] * r[0] - J[0, 1] * r[1]) / det,
                        (-J[1, 0] * r[0] + J[0, 0] * r[1]) / det,
                    ]
                )
                L = jnp.sqrt((dx * dx).sum())
                dx = dx * jnp.minimum(1.0, max_step / jnp.maximum(L, 1e-300))
                xn = x + dx
                return jnp.where(jnp.all(jnp.isfinite(xn)), xn, x)

            x = lax.fori_loop(0, self.n_newton, body, x0)
            J, r = jac_and_val(x, m0)
            det = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
            dets = jnp.where(det == 0, 1e-300, det)
            dx = jnp.stack(
                [
                    (J[1, 1] * r[0] - J[0, 1] * r[1]) / dets,
                    (-J[1, 0] * r[0] + J[0, 0] * r[1]) / dets,
                ]
            )
            res = jnp.sqrt((r * r).sum())
            step = jnp.sqrt((dx * dx).sum())
            return x, J, det, res, step

        x, J, det, res, step = jax.vmap(newton)(cent)
        conv = (
            jnp.isfinite(res) & (res < RES_TOL) & (step < STEP_TOL) & jnp.isfinite(det) & (det != 0)
        )
        near = jnp.sqrt(((x - cent) ** 2).sum(1)) <= 2.0 * s_stop
        good = valid & conv & near
        # ball test (Krawczyk / Newton-Kantorovich, as solver_certified.Classifier.ball_test): on B(x, rho), rho the
        # largest distance from x to the cell's vertices (so the cell lies in the ball), with A = J(x)^-1 (autodiff,
        # exact for the stable backend-B formulas away from singular centres), K_B = r sum_p M_up_p(|x - c_p| - rho)
        # (bounds the Lipschitz constant of D beta on the ball), kappa = ||A|| K_B rho: kappa < 1 and
        # ||A|| (|F(x)| + n) + kappa rho <= rho  =>  exactly one root of the exact model in B (n: the summed noise
        # cap + delta_fp). The cell then holds that root or none: "certified-unique".
        rho = jnp.maximum(jnp.sqrt(((V - x[:, None, :]) ** 2).sum(-1)).max(1), 1e-12)
        a11, a12, a21, a22 = J[:, 1, 1], -J[:, 0, 1], -J[:, 1, 0], J[:, 0, 0]
        dets = jnp.where(det == 0, 1e-300, det)
        A = (
            jnp.stack([jnp.stack([a11, a12], -1), jnp.stack([a21, a22], -1)], -2)
            / dets[:, None, None]
        )
        AtA = jnp.einsum("nki,nkj->nij", A, A)
        tr_, dt_ = (
            AtA[:, 0, 0] + AtA[:, 1, 1],
            AtA[:, 0, 0] * AtA[:, 1, 1] - AtA[:, 0, 1] * AtA[:, 1, 0],
        )
        normA = jnp.sqrt(0.5 * (tr_ + jnp.sqrt(jnp.maximum(tr_ * tr_ - 4 * dt_, 0.0))))
        KB = ratio * self.bounds.M_ball(self._params(m0), x, rho)
        n_pt = self._noise_pt(ratio)
        if (
            self.phase5
        ):  # input-coordinate rounding amplified by the Lipschitz constant (2026-11-30)
            n_pt = n_pt + ratio * self.bounds.input_noise_ball(self._params(m0), x, rho)
        kappa = normA * KB * rho
        ball_ok = (
            conv & jnp.isfinite(kappa) & (kappa < 1) & (normA * (res + n_pt) + kappa * rho <= rho)
        )
        if not self.ball_test:  # pre-fix finish (timing comparison only)
            ball_ok = conv & near
        unres_raw = valid & ~ball_ok
        # phase 3: proven-faint cells (every point has |mu| < mu_faint, see faint_cells) do not raise the flag
        sing_f = (
            singular_setup(self._params(m0), self.bounds, m0["bdata"])
            if (self.faint_test and self.backend == "B")
            else None
        )
        if sing_f is not None and self.mu_faint > 0:
            faint = (
                faint_cells(self._params(m0), self.bounds, sing_f, V, ratio, self.mu_faint) & valid
            )
        else:
            faint = jnp.zeros_like(valid)
        if (
            self.faint_core and self.faint_test and self.mu_faint > 0 and self.backend == "B"
        ):  # phase 6: core class
            core_f = core_setup(self._params(m0))
            if core_f is not None:
                gV = V.mean(1)
                rV = jnp.sqrt(((V - gV[:, None]) ** 2).sum(-1)).max(1)
                faint = faint | (
                    faint_core_cells(
                        self._params(m0),
                        self.bounds,
                        core_f,
                        self.lammin,
                        gV,
                        rV,
                        ratio,
                        self.mu_faint,
                    )
                    & valid
                )
        unres = unres_raw & ~faint
        if self.phase5:
            # finding 9: x = c_p solves the IMPLEMENTED map (alpha_p(c_p) = 0) but is not a point of the exact map; an
            # uncertified Newton point there is never returned and its cell always counts as unresolved (flag)
            params_ = self._params(m0)
            zc5 = [params_["sis"]["c"], params_["sie"]["c"]]
            if params_["dpie"]["b0"].shape[0]:
                zc5.append(
                    jnp.where((params_["dpie"]["ra"] == 0)[:, None], params_["dpie"]["c"], jnp.inf)
                )
            zc5 = jnp.concatenate(zc5)
            if zc5.shape[0]:
                fz5 = jnp.all(
                    jnp.isfinite(zc5), -1
                )  # cored dPIEs carry an infinite placeholder centre
                zcf5 = jnp.where(fz5[:, None], zc5, 0.0)
                dz5 = jnp.where(
                    fz5[None], jnp.sqrt(((x[:, None] - zcf5[None]) ** 2).sum(-1)), jnp.inf
                )
                tol5 = 1e-12 * (1.0 + jnp.abs(zcf5).max(-1))
                at_c = valid & conv & ~ball_ok & jnp.any(dz5 <= tol5[None], axis=1)
            else:
                at_c = jnp.zeros_like(valid)
            good = good & ~at_c
            # the contract is the field box: unresolved cells entirely outside it do not count
            o5 = jnp.asarray(self.field["origin"], dtype=jnp.float64)
            h5 = 0.5 * float(self.field["size"])
            lo5, hi5 = V.min(1), V.max(1)
            meets = jnp.all((lo5 <= o5 + h5) & (hi5 >= o5 - h5), axis=1)
            unres = (unres & meets) | at_c
        n_unres = unres.sum()
        # unresolved cells within 2 sides of a zero-core (singular) centre: SIS, SIE, dPIE with ra = 0
        params = self._params(m0)
        # zone radius max(2 s_stop, 0.1 b): next to an isothermal centre |mu| ~ r / b, so |mu| > 0.1 needs r >~ 0.1 b
        # (heuristic in an external field; the strict flag counts only unresolved cells outside these zones)
        zc = [params["sis"]["c"], params["sie"]["c"]]
        zb = [params["sis"]["b"], params["sie"]["b"]]
        if params["dpie"]["b0"].shape[0]:
            zc.append(jnp.where((params["dpie"]["ra"] == 0)[:, None], params["dpie"]["c"], jnp.inf))
            zb.append(params["dpie"]["b0"])
        zc, zb = jnp.concatenate(zc), jnp.concatenate(zb)
        if zc.shape[0]:
            dz = jnp.sqrt(((cent[:, None] - zc[None]) ** 2).sum(-1))
            sing = jnp.any(dz <= jnp.maximum(2.0 * s_stop, 0.1 * zb)[None], axis=1)
        else:
            sing = jnp.zeros((K,), bool)
        n_unres_sing = (unres & sing).sum()
        # de-duplicate (K x K): keep the first of each cluster
        dxy = jnp.sqrt(((x[:, None] - x[None]) ** 2).sum(-1))
        earlier = jnp.tril(jnp.ones((K, K), bool), -1)
        dup = jnp.any(good[None, :] & earlier & (dxy < DEDUP), axis=1)
        root = good & ~dup
        mu = 1.0 / jnp.where(det == 0, jnp.inf, det)
        img = root & (jnp.abs(mu) > self.mu_threshold)
        if self.phase5:  # the contract: images inside the field box
            o5 = jnp.asarray(self.field["origin"], dtype=jnp.float64)
            img = img & jnp.all(jnp.abs(x - o5[None]) <= 0.5 * float(self.field["size"]), axis=1)
        # implicit-function step: value = one more Newton step, derivative = -J^-1 dF/dp
        xs = lax.stop_gradient(x)
        Js = lax.stop_gradient(J)
        Fx = jax.vmap(lambda z: F(z, model))(xs)
        Jsafe = jnp.where(root[:, None, None], Js, jnp.eye(2)[None])
        x_out = xs - jnp.linalg.solve(Jsafe, Fx[..., None])[..., 0]
        x_out = jnp.where(img[:, None], x_out, jnp.nan)
        cert = img & ball_ok
        if self.repair_polar:  # phase 7 part B
            ex = self._repair_polar(model, m0, beta, ratio, V, valid, ball_ok, faint, x, root, F)
            if ex is not None:
                x_out = jnp.concatenate([x_out, ex["images"]])
                img = jnp.concatenate([img, ex["image_valid"]])
                mu = jnp.concatenate([mu, ex["mu"]])
                root = jnp.concatenate([root, ex["root_valid"]])
                cert = jnp.concatenate([cert, jnp.zeros_like(ex["image_valid"])])
                xdiag = {"n_repair_cand": ex["n_cand"], "n_repair_images": ex["image_valid"].sum()}
            else:
                xdiag = {"n_repair_cand": jnp.int32(0), "n_repair_images": jnp.int32(0)}
        else:
            xdiag = {}
        Kd = det.shape[0]
        return xdiag | {
            "images": x_out,
            "image_valid": img,
            "image_certified": cert,
            "mu": jnp.where(root, mu, jnp.nan),
            "root_valid": root,
            "n_roots": root[:Kd].sum(),
            "parity_sum": jnp.sum(jnp.where(root[:Kd], jnp.sign(det), 0)).astype(jnp.int32),
            "n_unresolved": n_unres,
            "n_unresolved_singular": n_unres_sing,
            "unresolved_mask": unres,
            "n_unresolved_raw": unres_raw.sum(),
            "n_faint": (unres_raw & faint).sum(),
            "faint_mask": unres_raw & faint,
            "newton_residual": jnp.where(valid, res, jnp.nan),
            "newton_V": V,
            "n_ball_ok": (valid & ball_ok).sum(),
            "n_conv_near_not_unique": (valid & conv & near & ~ball_ok).sum(),
            # phase 7 (2026-11-30): per-slot diagnostics (outputs only; nothing above depends on them)
            "newton_x": x,
            "newton_valid": valid,
            "conv_mask": valid & conv,
            "near_mask": valid & near,
            "ball_ok_mask": valid & ball_ok,
            "dup_mask": good & dup,
            "newton_step": jnp.where(valid, step, jnp.nan),
            "atc_mask": (at_c if self.phase5 else jnp.zeros_like(valid)),
            "mu_all": mu[:Kd],
        }

    def _repair_polar(self, model, m0, beta, ratio, V, valid, ball_ok, faint, x, root, F):
        """Part B repair (see repair_polar in __init__). Returns the extra outputs (static size U n_rho n_phi) or None
        when the model has no zero-core centre."""
        U, nr, nphi, nit = self.repair_polar
        params = self._params(m0)
        zc = [params["sis"]["c"], params["sie"]["c"]]
        if params["dpie"]["b0"].shape[0]:
            zc.append(jnp.where((params["dpie"]["ra"] == 0)[:, None], params["dpie"]["c"], jnp.inf))
        zc = jnp.concatenate(zc)
        if zc.shape[0] == 0:
            return None
        fz = jnp.all(jnp.isfinite(zc), -1)
        zcf = jnp.where(fz[:, None], zc, 1e30)
        s_stop = float(self.sides[-1])
        cent = V.mean(1)
        side = jnp.sqrt(((V[:, 0] - V[:, 1]) ** 2).sum(-1))
        dz = jnp.sqrt(((cent[:, None] - zcf[None]) ** 2).sum(-1))  # (K, Z)
        jz = jnp.argmin(dz, axis=1)
        dmin = jnp.min(dz, axis=1)
        cand = valid & ~ball_ok & ~faint & (dmin <= 2.0 * side)
        indu, vu, ncand, _ = select_top(cand, dmin, U)
        cu, su, gu = zcf[jz[indu]], side[indu], cent[indu]  # (U,2), (U,), (U,2)
        lr = jnp.linspace(math.log(1e-4), math.log(2.0), nr)
        ph = jnp.linspace(0.0, 2 * math.pi, nphi, endpoint=False)
        Z0 = jnp.stack(jnp.meshgrid(lr, ph, indexing="ij"), -1).reshape(
            -1, 2
        )  # (M, 2): log(rho / side), phi
        M = Z0.shape[0]
        Zs = jnp.concatenate(
            [
                Z0[None, :, :1] + jnp.log(su)[:, None, None],
                jnp.broadcast_to(Z0[None, :, 1:], (U, M, 1)),
            ],
            -1,
        )

        def Xof(z, c):
            return c + jnp.exp(z[0]) * jnp.stack([jnp.sin(z[1]), jnp.cos(z[1])])

        def one(z0, c):
            G = lambda z: F(Xof(z, c), m0)

            def body(_, z):
                J = jax.jacfwd(G)(z)
                r = G(z)
                det = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
                det = jnp.where(det == 0, 1e-300, det)
                dz_ = -jnp.stack(
                    [
                        (J[1, 1] * r[0] - J[0, 1] * r[1]) / det,
                        (-J[1, 0] * r[0] + J[0, 0] * r[1]) / det,
                    ]
                )
                L = jnp.sqrt((dz_ * dz_).sum())
                zn = z + dz_ * jnp.minimum(1.0, 1.0 / jnp.maximum(L, 1e-300))
                return jnp.where(jnp.all(jnp.isfinite(zn)), zn, z)

            z = lax.fori_loop(0, nit, body, z0)
            xx = Xof(z, c)
            J = jax.jacfwd(lambda q: F(q, m0))(xx)
            r = F(xx, m0)
            det = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
            dets = jnp.where(det == 0, 1e-300, det)
            dx = jnp.stack(
                [
                    (J[1, 1] * r[0] - J[0, 1] * r[1]) / dets,
                    (-J[1, 0] * r[0] + J[0, 0] * r[1]) / dets,
                ]
            )
            res, step = jnp.sqrt((r * r).sum()), jnp.sqrt((dx * dx).sum())
            conv = (
                jnp.isfinite(res)
                & (res < RES_TOL)
                & (step < STEP_TOL)
                & jnp.isfinite(det)
                & (det != 0)
            )
            return xx, J, det, conv

        xe, Je, de, ce = jax.vmap(jax.vmap(one, in_axes=(0, None)))(Zs, cu)  # (U, M, ...)
        xe, Je, de, ce = xe.reshape(-1, 2), Je.reshape(-1, 2, 2), de.reshape(-1), ce.reshape(-1)
        vrep = jnp.repeat(vu, M)
        near = jnp.sqrt(((xe - jnp.repeat(gu, M, axis=0)) ** 2).sum(-1)) <= 2.0 * s_stop
        atz = jnp.any(jnp.sqrt(((xe[:, None] - zcf[None]) ** 2).sum(-1)) <= 1e-8, axis=1)
        good = vrep & ce & near & ~atz & jnp.isfinite(de) & (de != 0)
        d_old = jnp.any(
            root[None, :] & (jnp.sqrt(((xe[:, None] - x[None]) ** 2).sum(-1)) < DEDUP), axis=1
        )
        N = xe.shape[0]
        dxy = jnp.sqrt(((xe[:, None] - xe[None]) ** 2).sum(-1))
        d_new = jnp.any(
            good[None, :] & jnp.tril(jnp.ones((N, N), bool), -1) & (dxy < DEDUP), axis=1
        )
        rootE = good & ~d_old & ~d_new
        muE = 1.0 / jnp.where(de == 0, jnp.inf, de)
        imgE = rootE & (jnp.abs(muE) > self.mu_threshold)
        o5 = jnp.asarray(self.field["origin"], dtype=jnp.float64)
        imgE = imgE & jnp.all(jnp.abs(xe - o5[None]) <= 0.5 * float(self.field["size"]), axis=1)
        xs, Js = lax.stop_gradient(xe), lax.stop_gradient(Je)
        Fx = jax.vmap(lambda z: F(z, model))(xs)
        Jsafe = jnp.where(rootE[:, None, None], Js, jnp.eye(2)[None])
        xo = xs - jnp.linalg.solve(Jsafe, Fx[..., None])[..., 0]
        return {
            "images": jnp.where(imgE[:, None], xo, jnp.nan),
            "image_valid": imgE,
            "mu": muE,
            "root_valid": rootE,
            "n_cand": ncand,
        }

    # ---------------------------------------------------------------- static cost
    def static_cost(self, n_profiles, S=1):
        K, n_lev, Nv, N0 = self.K, self.n_levels, len(self.verts_np), len(self.V0_np)
        nn, Kn = self.n_newton, self.K_newton
        per_source_trace = 3 * K * (n_lev - 1)
        # Newton: n_newton jacfwd (primal + 2 tangents) + final jacfwd + the implicit step (1), on K_newton slots
        per_source_newton_pts = Kn * (nn + 1) + Kn
        per_source_newton_jvp_equiv = Kn * (nn + 1) * 3 + Kn
        return {
            "K": K,
            "K_newton": Kn,
            "S": S,
            "n_levels": n_lev,
            "newton_share": per_source_newton_jvp_equiv
            / (per_source_trace + per_source_newton_jvp_equiv),
            "lattice_vertices": Nv,
            "lattice_triangles": N0,
            "per_model_points_traced": Nv,
            "per_model_bound_evals": N0 * n_profiles,
            "per_source_points_traced_search": per_source_trace,
            "per_source_newton_points": per_source_newton_pts,
            "per_source_newton_eval_equiv": per_source_newton_jvp_equiv,
            "per_source_bound_evals": 4 * K * n_profiles * (n_lev - 1),
            "per_source_total_eval_equiv": per_source_trace + per_source_newton_jvp_equiv,
            "per_model_total_eval_equiv": Nv + S * (per_source_trace + per_source_newton_jvp_equiv),
            "largest_array_per_level_floats": S * 4 * K * n_profiles,
            "largest_array_per_level_MB": S * 4 * K * n_profiles * 8 / 1e6,
            "level0_bound_array_floats": N0 * n_profiles * 3,
            "level0_traced_array_floats": S * N0 * 6,
            "carry_floats": S * K * 12,
            # phase 2 (2026-11-29): finish ball test and cut test (bound-type work, not deflections)
            "per_source_ball_bound_evals": Kn * n_profiles,
            "per_source_cut_cells": (4 * K * (n_lev - 1) + N0)
            if (self.cut_keep or self.cut_finish)
            else 0,
            "per_source_cut_curve_point_tri_dists": ((4 * K * (n_lev - 1) + N0) * N_CUT_PHI)
            if (self.cut_keep or self.cut_finish)
            else 0,
        } | (
            {}
            if self.cut_C is None
            else {
                # phase 3 compaction: radial tests on min(Cr, cells) slots per level; SIE curve on C slots per level
                "per_source_cut_cells": min(self.cut_Cr or K, N0)
                + (n_lev - 1) * min(self.cut_Cr or K, 4 * K),
                "per_source_cut_curve_point_tri_dists": n_lev
                * self.cut_C
                * (
                    N_CUT_PHI
                    if self.sie_refine is None
                    else (N_CUT_PHI // CUT_BLOCK + self.sie_refine * CUT_BLOCK)
                ),
                "per_source_faint_cells": self.K_newton if self.faint_test else 0,
            }
        )
