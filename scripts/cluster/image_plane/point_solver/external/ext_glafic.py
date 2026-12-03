"""glafic2 on a code-neutral model (ext_models). Each amplitude times the model's distance ratio r.

  dpie   glafic `jaffe` (Keeton's pseudo-Jaffe: two cored isothermal ellipsoids), kappa = B/2 [1/sqrt(s^2 + xi^2) -
         1/sqrt(a^2 + xi^2)], xi = sqrt(x'^2 + y'^2/q^2) on the major axis x'. PyAutoGalaxy's dPIE is Kassiola & Kovner
         with rho = (1+q)/2 xi, so s = 2 ra/(1+q), a = 2 rs/(1+q); B is measured from the PyAutoGalaxy convergence
         at 5 points (must be constant). glafic: s = rcore/sqrt(q), a = rtrun/sqrt(q), B = b(1)/sqrt(q),
         b(1) = 4 pi (sigma/c)^2 D_LS/D_S measured in glafic itself (an SIS of 1000 km/s).
  sie    glafic `sie` with zero core, B from the convergence the same way.
  nfw    glafic `nfw` (elliptical density, Schramm integrals; exact) or `anfw` (Oguri 2021 approximation):
         glafic's radius is sqrt(q) xi, so rs_g = sqrt(q) rs, same kappa_s; the mass M is found by bisection in glafic.
  shear  glafic `pert` at zs_fid = zs, gamma = r |gamma|, angle from the PyAutoGalaxy deflection at (1, 0).
Angles: glafic measures from +y; the offsets below were fixed by the deflection check (check_glafic).
Image search: glafic's point_solve (regular grid of pix_poi with adaptive refinement to maxlev near critical curves).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import _paths  # noqa: E402

EXT = (
    _paths.EXT_DIR
)  # builds from external/build.sh ($PSR_EXT_DIR; default output/point_solver/external)
WORKER = HERE / "gl_worker.py"
OFFSETS = {
    "ell": 90.0,
    "nfw": 90.0,
    "pert": 0.0,
}  # theta_glafic = phi + offset (degrees); set by the check


class Unsupported(ValueError):
    pass


def _env(threads=1):
    e = dict(os.environ)
    e["LD_LIBRARY_PATH"] = f"{EXT / 'deps' / 'lib'}" + (
        ":" + e["LD_LIBRARY_PATH"] if e.get("LD_LIBRARY_PATH") else ""
    )
    e["PYTHONPATH"] = str(EXT / "pydeps")
    e["OMP_NUM_THREADS"] = str(threads)
    return e


def _kappa(obj, pts_yx):
    import autoarray as aa

    return np.asarray(obj.convergence_2d_from(grid=aa.Grid2DIrregular(pts_yx)), float).ravel()


def _B(c, s, a):
    """Amplitude B of kappa = B/2 [1/sqrt(s^2+xi^2) - 1/sqrt(a^2+xi^2)] matching the PyAutoGalaxy profile."""
    import autogalaxy as ag

    o = c["obj"]
    q, phi = c["q"], np.radians(c["phi"])
    ell = tuple(getattr(o, "ell_comps", (0.0, 0.0)))
    if c["kind"] == "dpie":
        loc = ag.mp.dPIEMassB0(centre=(0.0, 0.0), ell_comps=ell, ra=o.ra, rs=o.rs, b0=o.b0)
    else:
        loc = ag.mp.Isothermal(centre=(0.0, 0.0), ell_comps=ell, einstein_radius=o.einstein_radius)
    t = np.array([0.37, 1.3, 2.9, 0.8, 5.1])
    w = np.array([0.0, 0.4, 1.1, 2.0, 0.7])  # angle from the major axis
    xm, ym = t * np.cos(w), t * np.sin(w)  # major-axis frame
    x = xm * np.cos(phi) - ym * np.sin(phi)
    y = xm * np.sin(phi) + ym * np.cos(phi)
    k = _kappa(loc, np.stack([y, x], axis=1))
    xi2 = xm**2 + ym**2 / q**2
    shape = 0.5 * (1 / np.sqrt(s * s + xi2) - (1 / np.sqrt(a * a + xi2) if np.isfinite(a) else 0.0))
    B = k / shape
    if not np.allclose(B, B[0], rtol=1e-7):
        raise Unsupported(f"{c['kind']}: convergence is not of the assumed form (B = {B})")
    return float(np.median(B))


def prepare(model, nfw_model="nfw"):
    r = model["ratio"]
    out = []
    for c in model["comps"]:
        k = c["kind"]
        if k == "dpie":
            q = c["q"]
            s, a = 2 * c["ra"] / (1 + q), 2 * c["rs"] / (1 + q)
            B = _B(c, s, a)
            out.append(
                {
                    "kind": "jaffe",
                    "x": c["x"],
                    "y": c["y"],
                    "q": q,
                    "theta_e": c["phi"] + OFFSETS["ell"],
                    "B": r * B,
                    "rcore": s * np.sqrt(q),
                    "rtrun": a * np.sqrt(q),
                }
            )
        elif k == "sie":
            B = _B(c, 0.0, np.inf)
            out.append(
                {
                    "kind": "sie",
                    "x": c["x"],
                    "y": c["y"],
                    "q": c["q"],
                    "theta_e": c["phi"] + OFFSETS["ell"],
                    "B": r * B,
                }
            )
        elif k == "nfw":
            out.append(
                {
                    "kind": "nfw",
                    "model": nfw_model,
                    "x": c["x"],
                    "y": c["y"],
                    "q": c["q"],
                    "theta_e": c["phi"] + OFFSETS["nfw"],
                    "kappa_s": r * c["kappa_s"],
                    "rs_g": np.sqrt(c["q"]) * c["rs"],
                }
            )
        elif k == "shear":
            import autoarray as aa

            d = np.asarray(c["obj"].deflections_yx_2d_from(grid=aa.Grid2DIrregular([[0.0, 1.0]])))[
                0
            ]
            g, t = float(np.hypot(d[0], d[1])), float(np.degrees(0.5 * np.arctan2(d[0], d[1])))
            out.append({"kind": "pert", "gamma": r * g, "theta_g": t + OFFSETS["pert"]})
        else:
            raise Unsupported(k)
    for o in out:
        for kk, v in o.items():
            if isinstance(v, np.floating):
                o[kk] = float(v)
    return {"zl": model["zl"], "zs": model["zs"], "comps": out}


def _run(job, threads=1):
    with tempfile.TemporaryDirectory(prefix="gl_") as d:
        d = Path(d)
        (d / "job.json").write_text(json.dumps(job))
        p = subprocess.run(
            [sys.executable, str(WORKER), "job.json", "out.json"],
            cwd=d,
            env=_env(threads),
            capture_output=True,
            text=True,
        )
        if p.returncode != 0 or not (d / "out.json").exists():
            raise RuntimeError(
                f"glafic worker failed ({p.returncode}): {p.stderr[-2000:]} {p.stdout[-2000:]}"
            )
        return json.loads((d / "out.json").read_text())


def beta(model, field, pts_xy, nfw_model="nfw"):
    gm = prepare(model, nfw_model)
    out = _run({"model": gm, "field": field, "mode": "beta", "points": np.asarray(pts_xy).tolist()})
    return np.asarray(out["beta"], float), out


def images(model, field, betas_xy, pix_poi, maxlev, repeats=5, nfw_model="nfw", threads=1):
    gm = prepare(model, nfw_model)
    out = _run(
        {
            "model": gm,
            "field": field,
            "mode": "images",
            "betas": np.asarray(betas_xy).tolist(),
            "pix_poi": pix_poi,
            "maxlev": maxlev,
            "repeats": repeats,
        },
        threads,
    )
    ims = [np.asarray([p[:2] for p in fam], float).reshape(-1, 2) for fam in out["images"]]
    return ims, {"median_s": out["time"]["median_s"], "calls_s": out["time"]["calls_s"]}
