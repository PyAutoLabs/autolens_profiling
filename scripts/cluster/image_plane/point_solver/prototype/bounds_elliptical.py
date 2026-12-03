# RESEARCH PROTOTYPE (point_solver_robust, 2026-11-28 to 2026-12-03), not library code: kept because it is the
# code the evidence in results/cluster/image_plane/point_solver/ was produced with. The library version is
# al.CertifiedPointSolver (PyAutoLens#909). See scripts/cluster/image_plane/point_solver/README.md.
"""NumPy reference support for the elliptical dPIE (2026-11-30): bounds.py-style ProfileBounds for its pieces, and a
numerically stable tracer for the uncapped NumPy certified solver (solver_certified.solve_certified(..., lb=...)).

    lm_s = stable_lensmap(lm)                    # same model; elliptical dPIEs evaluated in the stable piece form
    lb = lens_bounds_e(lm_s)                     # like bounds.lens_bounds, elliptical dPIEs split into pieces
    out = solve_certified(lm_s, beta, field, cfg, lb=lb)

Pieces (pie_elliptical.pieces_of): zero-core -> the library ``Isothermal`` (b = b0, the dPIE's clipped ellipticity;
an ordinary bounds.py SIE bound, so the NumPy classifier's cut test applies to it) + a PIE piece (core rs, amp -b0);
cored -> two PIE pieces (ra, +K) and (rs, -K). A PIE piece's bound uses the same tables as the JAX solver
(results/elliptical_tables.npz, pie_elliptical.PieBounds semantics) and the SIE constant C_A(q) from the JAX SIE
q-table (results/certified_jax_tables.npz).

Why a stable tracer: the library's elliptical dPIE (log of a complex ratio) is NaN at x' = 0, y' = 2 c sqrt(eps) for
c = ra and rs and loses digits within ~1e-6 c of those points (error ~1e-15 K c / delta). ``dPIEMassB0Stable`` is
the same model in the arctan / arctanh form (equal to the library to ~1e-14" elsewhere, test_elliptical.py
deflection); its error is the piece noise 64 eps |amp| C_A(q).
"""

from __future__ import annotations

import sys as _sys  # noqa: E402  (autolens_profiling: the harness folder holds _paths.py)

_sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import _paths  # noqa: E402,F401  (harness, prototype/ and _oracle on sys.path)

import math

import numpy as np

import autoarray as aa
import autogalaxy as ag

import bounds as B
import pie_elliptical as PE

EDPIE_CLASSES = ("dPIEMass", "dPIEMassB0", "dPIEMassB0Stable")
_TAB: dict = {}


def _tables():
    if not _TAB:
        import solver_certified_jax as SJ

        t = PE.build_pie_tables()
        _TAB.update(m=np.asarray(t["pie_m"]), l=np.asarray(t["pie_l"]), q=np.asarray(t["pie_q"]))
        st = SJ.build_tables()
        _TAB.update(sie_q=np.asarray(st["sie_q"]), sie_CA=np.asarray(st["sie_CA"]))
    return _TAB


def sie_CA(q):
    T = _tables()
    lnq0 = math.log(T["sie_q"][0])
    dl = math.log(T["sie_q"][1]) - lnq0
    i = int(np.clip(math.floor((math.log(max(q, 1e-300)) - lnq0) / dl), 0, len(T["sie_q"]) - 2))
    return float(T["sie_CA"][i]) if q >= T["sie_q"][0] * (1 - 1e-12) else math.inf


class dPIEMassB0Stable(ag.mp.dPIEMassB0):
    """The library's elliptical dPIE, evaluated in the stable piece form (pie_elliptical.pie_frame); zero at a
    zero-core centre (the convention of the library's Isothermal and spherical dPIE). NumPy only."""

    @aa.decorators.to_vector_yx
    @aa.decorators.transform(rotate_back=True)
    def deflections_yx_2d_from(self, grid, xp=np, **kwargs):
        ellip = float(self._ellip(np))
        q = (1.0 - ellip) / (1.0 + ellip)
        x, y = grid.array[:, 1], grid.array[:, 0]
        ra, rs, b0 = float(self.ra), float(self.rs), float(self.b0)
        if ra > 0:
            K = b0 * rs / (rs - ra)
            y1, x1 = PE.pie_frame(y, x, q, ra, K, xp=np)
        else:
            K = b0
            with np.errstate(all="ignore"):
                y1, x1 = _sie_frame_np(y, x, q, b0)
        y2, x2 = PE.pie_frame(y, x, q, rs, K, xp=np)
        return np.vstack((y1 - y2, x1 - x2)).T


def _sie_frame_np(dy, dx, q, b):
    """Library Isothermal in its frame (the c = 0 limit of pie_frame), exactly 0 at the centre."""
    e2 = 1.0 - q * q
    small = e2 < 1.0e-4
    e = math.sqrt(1.0 if small else e2)
    psi2 = q * q * dx * dx + dy * dy
    is_c = psi2 == 0.0
    psi = np.sqrt(np.where(is_c, 1.0, psi2))
    A = b * 2.0 * q / (1.0 + q)
    zy, zx = dy / psi, dx / psi
    if small:
        uy, ux = e2 * zy * zy, -e2 * zx * zx
        ay = A * zy * (1.0 + uy * (1.0 / 3.0 + uy * (1.0 / 5.0 + uy / 7.0)))
        ax = A * zx * (1.0 + ux * (1.0 / 3.0 + ux * (1.0 / 5.0 + ux / 7.0)))
    else:
        ay = A * np.arctanh(e * zy) / e
        ax = A * np.arctan(e * zx) / e
    return np.where(is_c, 0.0, ay), np.where(is_c, 0.0, ax)


class PiePieceProfile:
    """A PIE piece as a profile-like object (deflections_yx_2d_from(grid=...)), for the NumPy classifier."""

    def __init__(self, pc):
        self.pc = pc
        self.centre = tuple(pc["c"])

    def deflections_yx_2d_from(self, grid, xp=np, **kwargs):
        X = np.asarray(grid.array if hasattr(grid, "array") else grid, float).reshape(-1, 2)
        pc = self.pc
        out = PE.pie_defl(
            np.array([pc["c"]], float),
            np.array([pc["q"]]),
            np.array([pc["phi"]]),
            np.array([pc["core"]]),
            np.array([pc["amp"]]),
            X,
            xp=np,
        )
        return out[0]


class PieceBound(B.ProfileBound):
    """bounds.py-style bound for one PIE piece (kind "pie"), physical units."""

    def _look(self, name, d):
        T = _tables()
        q = self.C["q"]
        lnq0 = math.log(T["q"][0])
        dl = math.log(T["q"][1]) - lnq0
        iq = int(np.clip(math.floor((math.log(q) - lnq0) / dl), 0, len(T["q"]) - 2))
        t = np.asarray(d, float) / self.C["core"]
        with np.errstate(divide="ignore", invalid="ignore"):
            k = np.floor(np.log(np.maximum(t, 1e-300) / PE.T_LO) / math.log(PE.T_RHO)) + 1
        k = np.where(t < PE.T_LO, 0, k)
        k = np.clip(k, 0, PE.N_T - 1).astype(np.int64)
        v = T[name][iq][k]
        return np.where(q < PE.Q_MIN * (1 - 1e-12), np.inf, v)

    def M_env(self, d, pointwise=False):
        return abs(self.C["amp"]) * self._look("m", d) / self.C["core"] ** 2

    def L_env(self, d):
        return abs(self.C["amp"]) * self._look("l", d) / self.C["core"]

    def A_env(self, d, D):
        l0 = self.L_env(np.zeros_like(np.asarray(D, float)))
        return np.minimum(self.A_max, l0 * np.asarray(D, float))

    @property
    def A_max(self):
        return abs(self.C["amp"]) * sie_CA(self.C["q"])

    def eps(self, d, D, R, lmax, mode="full"):
        c2 = self.M_env(d) * (R * R / 2)
        if mode == "c2":
            return c2
        c0 = 2 * self.A_env(d, D)
        if mode == "c2c0":
            return np.minimum(c2, c0)
        return np.minimum(np.minimum(c2, self.L_env(d) * lmax), c0)

    def noise(self, r, repaired=False):
        # + input rounding of x - c: L_up(r) 8 eps (|x| + |c|), with |x| <= |c| + r + X_MAX_FIELD (fields of this project
        # are within +-62" of the origin)
        r = np.asarray(r, float)
        cabs = float(np.hypot(*np.asarray(self.centre, float).reshape(-1)[:2]))
        return PE.NOISE_FACTOR * B.EPS * self.A_max + self.L_env(r) * 8 * B.EPS * (
            2 * cabs + r + 200.0
        )

    def alpha_model(self, pts):
        return PiePieceProfile(self.pc).deflections_yx_2d_from(np.asarray(pts, float))


def stable_tracer(tracer):
    """A deep copy of the tracer with every elliptical dPIE replaced by dPIEMassB0Stable (same centre, ell_comps, ra,
    rs, b0); spherical dPIEs and every other profile untouched."""
    import copy

    t2 = copy.deepcopy(tracer)
    for g in t2.galaxies:
        for name, val in list(vars(g).items()):
            if isinstance(val, ag.mp.dPIEMassB0) and not isinstance(val, ag.mp.dPIEMassB0Sph):
                setattr(
                    g,
                    name,
                    dPIEMassB0Stable(
                        centre=tuple(float(v) for v in val.centre),
                        ell_comps=tuple(float(v) for v in val.ell_comps),
                        ra=float(val.ra),
                        rs=float(val.rs),
                        b0=float(val.b0),
                    ),
                )
    return t2


def stable_lensmap(lm):
    from lensmap import LensMap

    return LensMap(stable_tracer(lm.raw_tracer), lm.source_redshift, name=lm.name + "/stable")


def bounds_of_profile(p):
    """[(ProfileBound, profile-like object)] for one library profile (pieces for an elliptical dPIE)."""
    import autolens as al

    if type(p).__name__ not in EDPIE_CLASSES:
        return [(B.bound_for_profile(p), p)]
    try:
        pieces = PE.pieces_of(p)
    except ValueError as exc:
        return [
            (
                B.ProfileBound(
                    type(p).__name__,
                    "edpie",
                    "none",
                    np.asarray(p.centre, float),
                    "none",
                    note=str(exc),
                ),
                p,
            )
        ]
    out = []
    eps, q, phi = PE.ellip_q_phi(p.ell_comps)
    if q < PE.Q_MIN:
        return [
            (
                B.ProfileBound(
                    type(p).__name__,
                    "edpie",
                    "none",
                    np.asarray(p.centre, float),
                    "none",
                    note=f"q {q} < {PE.Q_MIN}",
                ),
                p,
            )
        ]
    for pc in pieces:
        if pc["family"] == "sie":
            e1, e2 = (float(v) for v in p.ell_comps)
            n = math.hypot(e1, e2)
            ell = (e1 * eps / n, e2 * eps / n) if n > 0 else (0.0, eps)
            iso = al.mp.Isothermal(centre=tuple(pc["c"]), ell_comps=ell, einstein_radius=pc["b"])
            out.append((B.bound_for_profile(iso), iso))
        else:
            pb = PieceBound(
                type(p).__name__ + ".pie",
                "pie",
                "enveloped (2-D table in q and r/core)",
                np.asarray(pc["c"], float),
                "pie",
                C={"q": pc["q"], "core": pc["core"], "amp": pc["amp"]},
                note="elliptical dPIE piece",
            )
            pb.pc = pc
            out.append((pb, PiePieceProfile(pc)))
    return out


def lens_bounds_e(lensmap):
    """As bounds.lens_bounds, with elliptical dPIEs split into pieces (bounds and matching profile-like objects)."""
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
