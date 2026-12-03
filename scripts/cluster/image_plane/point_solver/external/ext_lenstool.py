"""Lenstool (git-cral.univ-lyon1.fr/lenstool, built in external/lenstool) on a code-neutral model (ext_models).

Translation (each amplitude times the model's distance ratio r):
  dpie   profile 81 (Lenstool's own piemd; PyAutoGalaxy's dPIEMassB0 is a port of it):
         ellipticity = emass = (1 - q^2) / (1 + q^2), angle_pos = phi, core_radius = ra, cut_radius = rs,
         v_disp from  r b0 = 6 * 648000 * (v_disp / c)^2 * D_LS/D_S  (D_LS/D_S from Lenstool's own dratio)
  sie    profile 81 with core 0 and cut 1e8", b0 equivalent to theta_E found numerically (sie_b0_factor)
  nfw    profile 12, spherical only (Lenstool's elliptical NFW has an elliptical POTENTIAL, Golse & Kneib 2002,
         a different model): scale_radius = rs, v_disp from  4 r kappa_s rs = 6 * 648000 (v/c)^2 D_LS/D_S
  shear  profile 14, gamma (divided by D_LS/D_S: Lenstool scales it too) and angle_pos from the PyAutoGalaxy
         deflection at (1, 0)
Image search: Lenstool's e_lensing (uniform triangle grid of `number`^2 points over the field, then its refinement).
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
C_KMS = 299792.458
PIA_C2 = 7.209970e-06  # Lenstool constant.h (648000 / c^2, rounded)
K_LT = 6.0 * PIA_C2 * C_KMS**2  # b0 = K_LT (v/c)^2
WORKER = HERE / "lt_worker.py"


class Unsupported(ValueError):
    pass


def _env(threads=1):
    e = dict(os.environ)
    lib = f"{EXT / 'lenstool' / 'lib'}:{EXT / 'deps' / 'lib'}"
    e["LD_LIBRARY_PATH"] = lib + (":" + e["LD_LIBRARY_PATH"] if e.get("LD_LIBRARY_PATH") else "")
    first = (
        EXT / "pydeps_first"
    )  # RAL only: astropy that works with the venv's numpy (absent on the laptop)
    e["PYTHONPATH"] = (f"{first}:" if first.is_dir() else "") + str(EXT / "pydeps")
    e["OMP_NUM_THREADS"] = str(threads)
    return e


def sie_b0_factor(c):
    """b0 of a zero-core, uncut dPIEMassB0 equal to PyAutoGalaxy's Isothermal(theta_E = 1) at this q (checked at
    6 points: the ratio must be constant)."""
    import autogalaxy as ag
    import autoarray as aa

    iso = ag.mp.Isothermal(centre=(0.0, 0.0), ell_comps=c["obj"].ell_comps, einstein_radius=1.0)
    dp = ag.mp.dPIEMassB0(centre=(0.0, 0.0), ell_comps=c["obj"].ell_comps, ra=0.0, rs=1e8, b0=1.0)
    g = aa.Grid2DIrregular(
        [[0.3, 1.1], [-2.0, 0.4], [1.5, -1.5], [0.05, 0.02], [-0.7, -3.0], [2.2, 2.9]]
    )
    a = np.asarray(iso.deflections_yx_2d_from(grid=g))
    b = np.asarray(dp.deflections_yx_2d_from(grid=g))
    k = a / b
    if not np.allclose(k, k.flat[0], rtol=1e-6):
        raise Unsupported(f"SIE is not a dPIE multiple at q={c['q']}: {k.ravel()}")
    return float(np.median(k))


def shear_lt(c):
    """Lenstool type 14: alpha_x = g (cos2t x + sin2t y), alpha_y = g (sin2t x - cos2t y)."""
    import autoarray as aa

    a = np.asarray(c["obj"].deflections_yx_2d_from(grid=aa.Grid2DIrregular([[0.0, 1.0]])))[
        0
    ]  # (y, x) at x = 1
    ay, ax = float(a[0]), float(a[1])
    return float(np.hypot(ax, ay)), float(np.degrees(0.5 * np.arctan2(ay, ax)))


def par_text(model, field, ngrid, dlsds, sources=None, cosmo=(70.0, 0.3, 0.7)):
    r = model["ratio"]
    blocks = []
    for i, c in enumerate(model["comps"]):
        k = c["kind"]
        if k in ("dpie", "sie"):
            if k == "dpie":
                b0, ra, rs = c["b0"], c["ra"], c["rs"]
            else:
                b0, ra, rs = c["theta_E"] * sie_b0_factor(c), 0.0, 1e8
            q = c["q"]
            emass = (1 - q * q) / (1 + q * q)
            v = float(C_KMS * np.sqrt(r * b0 / (K_LT * dlsds))) if b0 > 0 else 0.0
            body = (
                f"\tprofile 81\n\tx_centre {c['x']!r}\n\ty_centre {c['y']!r}\n\tellipticity {emass!r}\n"
                f"\tangle_pos {c['phi']!r}\n\tcore_radius {ra!r}\n\tcut_radius {rs!r}\n\tv_disp {v!r}\n"
            )
        elif k == "nfw":
            if c["q"] < 1 - 1e-12:
                raise Unsupported(
                    "Lenstool's elliptical NFW has an elliptical potential (Golse & Kneib 2002), not "
                    "an elliptical mass: a different model"
                )
            v = float(C_KMS * np.sqrt(4 * r * c["kappa_s"] * c["rs"] / (K_LT * dlsds)))
            body = (
                f"\tprofile 12\n\tx_centre {c['x']!r}\n\ty_centre {c['y']!r}\n\tellipticity 0.0\n\tangle_pos 0.0\n"
                f"\tscale_radius {c['rs']!r}\n\tv_disp {v!r}\n"
            )
        elif k == "shear":
            g, t = shear_lt(c)
            body = f"\tprofile 14\n\tx_centre 0.0\n\ty_centre 0.0\n\tgamma {r * g / dlsds!r}\n\tangle_pos {t!r}\n"
        else:
            raise Unsupported(k)
        blocks.append(f"potential O{i}\n{body}\tz_lens {model['zl']!r}\n\tend\n")
    oy, ox = field["origin"]
    h = field["size"] / 2
    src = f"\tsource 1 src.cat\n" if sources is not None else "\tsource 0\n"
    return (
        f"runmode\n\tverbose 0\n\timage 0\n{src}\tend\n"
        f"grille\n\tnombre {int(ngrid)}\n\tpolaire 0\n\tnlentille {len(blocks)}\n\tend\n"
        f"source\n\tz_source {model['zs']!r}\n\tend\n"
        f"champ\n\txmin {ox - h!r}\n\txmax {ox + h!r}\n\tymin {oy - h!r}\n\tymax {oy + h!r}\n\tend\n"
        f"cosmologie\n\tH0 {cosmo[0]}\n\tomegaM {cosmo[1]}\n\tomegaX {cosmo[2]}\n\twX -1.0\n\tend\n"
        + "".join(blocks)
        + "fini\n"
    )


def _run(par, job, sources=None, threads=1, keep=None):
    with tempfile.TemporaryDirectory(prefix="lt_") as d:
        d = Path(d)
        (d / "model.par").write_text(par)
        if sources is not None:
            (d / "src.cat").write_text(
                "".join(
                    f"S{i} {x!r} {y!r} 0.01 0.01 0.0 {z!r} 25.0\n"
                    for i, (x, y, z) in enumerate(sources)
                )
            )
        (d / "job.json").write_text(json.dumps(job))
        p = subprocess.run(
            [sys.executable, str(WORKER), "job.json", "out.json"],
            cwd=d,
            env=_env(threads),
            capture_output=True,
            text=True,
        )
        if keep:
            Path(keep).mkdir(parents=True, exist_ok=True)
            for f in ("model.par", "src.cat"):
                if (d / f).exists():
                    (Path(keep) / f).write_text((d / f).read_text())
        if p.returncode != 0 or not (d / "out.json").exists():
            raise RuntimeError(f"lenstool worker failed ({p.returncode}): {p.stderr[-2000:]}")
        return json.loads((d / "out.json").read_text())


def dlsds(model, field):
    par = par_text(model, field, 11, 1.0)
    return _run(par, {"mode": "dlsds", "zl": model["zl"], "zs": [model["zs"]]})["dlsds"][0]


def beta(model, field, pts_xy):
    d = dlsds(model, field)
    par = par_text(model, field, 11, d)
    out = _run(
        par,
        {
            "mode": "beta",
            "zl": model["zl"],
            "z": model["zs"],
            "points": np.asarray(pts_xy).tolist(),
        },
    )
    return np.asarray(out["beta"], float), d


def images(model, field, betas_xy, ngrid, repeats=5, threads=1, keep=None):
    """Images of each source (x, y) with Lenstool's search at grid `ngrid`. Returns (list of (N,2) arrays, info)."""
    d = dlsds(model, field)
    srcs = [(float(x), float(y), model["zs"]) for x, y in betas_xy]
    par = par_text(model, field, ngrid, d, sources=srcs)
    out = _run(
        par,
        {"mode": "images", "n_sources": len(srcs), "repeats": repeats},
        sources=srcs,
        threads=threads,
        keep=keep,
    )
    ims = [np.asarray([p[:2] for p in fam], float).reshape(-1, 2) for fam in out["images"]]
    return ims, {
        "dlsds": d,
        "t_init_s": out["t_init_s"],
        **out.get("time", {}),
        "repeat_equal": out.get("images_repeat_equal"),
    }
