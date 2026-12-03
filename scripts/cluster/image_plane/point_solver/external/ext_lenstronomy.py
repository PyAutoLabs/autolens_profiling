"""lenstronomy 1.14.3 (pip, installed in external/pydeps) on a code-neutral model (ext_models).

Translation (amplitudes times the distance ratio r; B from the PyAutoGalaxy convergence as in ext_glafic):
  dpie   exact as NIE(s) - NIE(a): lenstronomy's NIE has kappa = theta_E/2 [s^2 + q x^2 + y^2/q]^-1/2
         = theta_E/(2 sqrt q) [s^2/q + xi^2]^-1/2, so theta_E = B sqrt(q) and s_scale = s_mine sqrt(q),
         with s_mine = 2 ra/(1+q), a_mine = 2 rs/(1+q). Two lenstronomy profiles per dPIE (no
         mass-elliptical dPIE in lenstronomy; PJAFFE_ELLIPSE_POTENTIAL is a different model).
  sie    SIE, theta_E = B sqrt(q).
  nfw    spherical: NFW, alpha_Rs = 4 kappa_s rs (1 + ln 1/2); elliptical: NFW_ELLIPSE_CSE (Oguri 2021 CSE
         approximation of the elliptical-mass NFW), Rs = sqrt(q) rs.
  shear  SHEAR, (gamma1, gamma2) = PyAutoGalaxy deflection at (1, 0).
e1 = (1-q)/(1+q) cos 2phi, e2 = (1-q)/(1+q) sin 2phi.
Image search: LensEquationSolver.image_position_from_source (grid of min_distance over search_window, then
Newton-type refinement to precision_limit).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import _paths  # noqa: E402

EXT = (
    _paths.EXT_DIR
)  # builds from external/build.sh ($PSR_EXT_DIR; default output/point_solver/external)
if str(EXT / "pydeps") not in sys.path:
    sys.path.append(str(EXT / "pydeps"))

import ext_glafic as _G  # noqa: E402  (the convergence-amplitude helper)


class Unsupported(ValueError):
    pass


def _e12(q, phi):
    e = (1 - q) / (1 + q)
    t = np.radians(phi)
    return float(e * np.cos(2 * t)), float(e * np.sin(2 * t))


def translate(model):
    r = model["ratio"]
    names, kw = [], []
    for c in model["comps"]:
        k = c["kind"]
        if k == "dpie":
            q = c["q"]
            s, a = 2 * c["ra"] / (1 + q), 2 * c["rs"] / (1 + q)
            B = r * _G._B(c, s, a)
            e1, e2 = _e12(q, c["phi"])
            th = B * np.sqrt(q)
            names += ["NIE", "NIE"]
            kw += [
                {
                    "theta_E": th,
                    "e1": e1,
                    "e2": e2,
                    "s_scale": s * np.sqrt(q),
                    "center_x": c["x"],
                    "center_y": c["y"],
                },
                {
                    "theta_E": -th,
                    "e1": e1,
                    "e2": e2,
                    "s_scale": a * np.sqrt(q),
                    "center_x": c["x"],
                    "center_y": c["y"],
                },
            ]
        elif k == "sie":
            B = r * _G._B(c, 0.0, np.inf)
            e1, e2 = _e12(c["q"], c["phi"])
            names.append("SIE")
            kw.append(
                {
                    "theta_E": B * np.sqrt(c["q"]),
                    "e1": e1,
                    "e2": e2,
                    "center_x": c["x"],
                    "center_y": c["y"],
                }
            )
        elif k == "nfw":
            if c["q"] >= 1 - 1e-12:
                names.append("NFW")
                kw.append(
                    {
                        "Rs": c["rs"],
                        "alpha_Rs": 4 * r * c["kappa_s"] * c["rs"] * (1 + np.log(0.5)),
                        "center_x": c["x"],
                        "center_y": c["y"],
                    }
                )
            else:
                Rs = np.sqrt(c["q"]) * c["rs"]
                e1, e2 = _e12(c["q"], c["phi"])
                names.append("NFW_ELLIPSE_CSE")
                kw.append(
                    {
                        "Rs": Rs,
                        "alpha_Rs": 4 * r * c["kappa_s"] * Rs * (1 + np.log(0.5)),
                        "e1": e1,
                        "e2": e2,
                        "center_x": c["x"],
                        "center_y": c["y"],
                    }
                )
        elif k == "shear":
            import autoarray as aa

            d = np.asarray(c["obj"].deflections_yx_2d_from(grid=aa.Grid2DIrregular([[0.0, 1.0]])))[
                0
            ]
            names.append("SHEAR")
            kw.append(
                {"gamma1": r * float(d[1]), "gamma2": r * float(d[0]), "ra_0": 0.0, "dec_0": 0.0}
            )
        else:
            raise Unsupported(k)
    kw = [{k: float(v) for k, v in d.items()} for d in kw]
    return names, kw


def lens_model(names):
    from lenstronomy.LensModel.lens_model import LensModel

    return LensModel(names)


def beta(model, field, pts_xy):
    names, kw = translate(model)
    lm = lens_model(names)
    P = np.asarray(pts_xy, float)
    bx, by = lm.ray_shooting(P[:, 0], P[:, 1], kw)
    return np.stack([bx, by], axis=1), {"n_profiles": len(names)}


def images(
    model, field, betas_xy, min_distance, repeats=5, precision_limit=1e-10, num_iter_max=100
):
    from lenstronomy.LensModel.Solver.lens_equation_solver import LensEquationSolver

    names, kw = translate(model)
    lm = lens_model(names)
    sol = LensEquationSolver(lm)
    oy, ox = field["origin"]
    win = field["size"]

    def run():
        out = []
        for bx, by in betas_xy:
            x, y = sol.image_position_from_source(
                float(bx),
                float(by),
                kw,
                solver="lenstronomy",
                search_window=win,
                min_distance=min_distance,
                precision_limit=precision_limit,
                num_iter_max=num_iter_max,
                x_center=ox,
                y_center=oy,
                arrival_time_sort=False,
            )
            out.append(np.stack([x, y], axis=1).reshape(-1, 2))
        return out

    ims = run()
    ts = []
    for _ in range(int(repeats)):
        t0 = time.perf_counter()
        run()
        ts.append(time.perf_counter() - t0)
    return ims, {
        "median_s": float(np.median(ts)) if ts else None,
        "calls_s": ts,
        "n_profiles": len(names),
    }
