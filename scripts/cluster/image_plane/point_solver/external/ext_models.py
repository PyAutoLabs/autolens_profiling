"""External-code comparison (2026-12-03): a Problem's mass model in a code-neutral form.

    model_of(problem) -> dict(comps=[...], zl, zs, ratio, key)

Every component is in the problem's own frame, positions (x, y) in arcsec (PyAutoGalaxy centres are (y, x)),
position angles in degrees counter-clockwise from +x, axis ratio q = b/a <= 1. Amplitudes are the PyAutoGalaxy
values; the deflection to the problem's source plane is ``ratio`` times the sum of the raw profile deflections
(bounds.distance_ratio), so every writer multiplies the amplitude (b0, theta_E, kappa_s, gamma) by ``ratio``.

kinds
  dpie   b0, ra, rs, q, phi        dPIEMassB0 / dPIEMassB0Sph (and their Lenstool-parameter subclasses)
  sie    theta_E, q, phi           Isothermal / IsothermalSph (PyAutoGalaxy normalisation)
  nfw    kappa_s, rs, q, phi       NFW family with inner slope 1 (NFWMCRLudlow, NFWMCRLudlowSph, ...)
  shear  g1, g2                    ExternalShear (PyAutoGalaxy gamma_1, gamma_2)

The PyAutoGalaxy profile object is kept under "obj" (not serialised) for the deflection checks.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import _paths  # noqa: E402,F401  (prototype/ on sys.path)

import bounds as B  # noqa: E402


def _q_phi(ell_comps):
    import autogalaxy as ag

    q, phi = ag.convert.axis_ratio_and_angle_from(ell_comps=tuple(float(v) for v in ell_comps))
    return float(q), float(phi)


def component(p):
    import autogalaxy as ag

    y, x = (float(v) for v in getattr(p, "centre", (0.0, 0.0)))
    if isinstance(p, ag.mp.ExternalShear):
        return {"kind": "shear", "g1": float(p.gamma_1), "g2": float(p.gamma_2), "obj": p}
    q, phi = _q_phi(getattr(p, "ell_comps", (0.0, 0.0)))
    if isinstance(p, (ag.mp.dPIEMassB0, ag.mp.dPIEMassB0Sph)):
        return {
            "kind": "dpie",
            "x": x,
            "y": y,
            "q": q,
            "phi": phi,
            "b0": float(p.b0),
            "ra": float(p.ra),
            "rs": float(p.rs),
            "obj": p,
        }
    if isinstance(p, ag.mp.Isothermal):
        return {
            "kind": "sie",
            "x": x,
            "y": y,
            "q": q,
            "phi": phi,
            "theta_E": float(p.einstein_radius),
            "obj": p,
        }
    if isinstance(p, ag.mp.NFW) or isinstance(p, ag.mp.NFWSph):
        slope = float(getattr(p, "inner_slope", 1.0))
        if abs(slope - 1.0) > 1e-12:
            raise ValueError(f"gNFW inner slope {slope} not supported")
        return {
            "kind": "nfw",
            "x": x,
            "y": y,
            "q": q,
            "phi": phi,
            "kappa_s": float(p.kappa_s),
            "rs": float(p.scale_radius),
            "obj": p,
        }
    raise ValueError(f"profile {type(p).__name__} has no external translation")


def model_of(problem):
    lm = problem.lensmap
    profs = B.mass_profiles(lm)
    zs_l = sorted({z for _, z in profs})
    if len(zs_l) != 1:
        raise ValueError(
            f"{problem.label}: {len(zs_l)} lens planes; the comparison is single-plane only"
        )
    ratio, ok, _ = B.distance_ratio(lm, profs)
    if not ok:
        raise ValueError(f"{problem.label}: distance ratio not constant")
    comps = [component(p) for p, _ in profs]
    return {
        "comps": comps,
        "zl": zs_l[0],
        "zs": float(lm.source_redshift),
        "ratio": float(ratio),
        "key": (id(lm.raw_tracer), float(lm.source_redshift)),
    }


def kinds(model):
    out = {}
    for c in model["comps"]:
        k = c["kind"] + ("_ell" if c.get("q", 1.0) < 1.0 - 1e-12 else "")
        out[k] = out.get(k, 0) + 1
    return out


def strip(model):
    """JSON-safe copy (no profile objects)."""
    return {
        **{k: v for k, v in model.items() if k not in ("comps", "key")},
        "comps": [{k: v for k, v in c.items() if k != "obj"} for c in model["comps"]],
    }


def beta_ref(problem, pts_xy):
    """PyAutoGalaxy source-plane positions (x, y) of image-plane points (x, y), via the problem's LensMap."""
    pts = np.asarray(pts_xy, float)
    b = problem.lensmap.beta(pts[:, ::-1])
    return np.asarray(b, float)[:, ::-1]


def check_points(problem, n=400, seed=11):
    """Points for the deflection checks: uniform over the field, plus rings round every profile centre
    (radii 1e-3" to 3"), all inside the field."""
    rng = np.random.default_rng(seed)
    f = problem.field
    oy, ox = f["origin"]
    h = f["size"] / 2
    pts = [np.stack([ox + rng.uniform(-h, h, n), oy + rng.uniform(-h, h, n)], axis=1)]
    model = model_of(problem)
    for c in model["comps"]:
        if c["kind"] == "shear":
            continue
        r = 10 ** rng.uniform(-3, np.log10(3.0), 6)
        a = rng.uniform(0, 2 * np.pi, 6)
        pts.append(np.stack([c["x"] + r * np.cos(a), c["y"] + r * np.sin(a)], axis=1))
    P = np.concatenate(pts)
    keep = (np.abs(P[:, 0] - ox) <= h) & (np.abs(P[:, 1] - oy) <= h)
    return P[keep]
