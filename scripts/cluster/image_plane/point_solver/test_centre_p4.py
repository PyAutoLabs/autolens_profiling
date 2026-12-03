"""Phase 4 (2026-11-29), Part A: what PyAutoGalaxy does NOW at and near mass-profile centres, and whether the
project's backend B and noise model agree with it.

usage: python test_centre_p4.py [--n-prof 6]

For random profiles of every family the solver supports (IsothermalSph, Isothermal q 0.2-0.999 incl. 1 - 1e-5,
dPIEMassB0Sph ra = 0 and ra > 0, NFWSph, NFWMCRLudlowSph via NFWSph's code path), at r = 0 and r = 1e-12" ... 1e-3"
(40 log steps, 3 directions) plus r = 1e-3 ... 1e3 scales (60 log steps) for the noise formulas:
  lib_np   library deflection, NumPy path (xp=np)
  lib_jax  library deflection, JAX path (xp=jnp, under jit)
  B_new    backend B, phase-4 formulas (CENTRE_WORKAROUNDS False)
  B_old    backend B, phase-3 formulas (CENTRE_WORKAROUNDS True)
  exact    closed form in mpmath (80 digits) at the fp input point (dv = mp(x) - mp(c), exact)
Reported per family: value and finiteness at r = 0; max |impl - exact| / noise for the phase-4 noise model
(SJ.noise_point) and the phase-3 one; largest |B_new - lib_np| and |lib_jax - lib_np|; JAX gradient of the library
and B_new deflection w.r.t. position finite at the centre. A ratio > 1 is a FAILURE of that noise model.

Writes results/certified_jax/centre_p4.json and appends to results/_progress_certified_jax.md.
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import argparse
import json
import math
import time

import numpy as np
import mpmath as mp

import solver_certified_jax as SJ
import bounds as Bm
import jax
import jax.numpy as jnp

import autolens as al
import autoarray as aa
import autogalaxy.convert as conv
import cases as cs

mp.mp.dps = 80
OUT = cs.RESULTS / "certified_jax" / "centre_p4.json"
EPS = SJ.EPS


def profiles(rng, n):
    out = []
    for i in range(n):
        c = (
            tuple(float(v) for v in rng.uniform(-40, 40, 2))
            if i % 2
            else tuple(float(v) for v in rng.uniform(-0.5, 0.5, 2))
        )
        out.append(
            ("sis", al.mp.IsothermalSph(centre=c, einstein_radius=float(rng.uniform(0.02, 3))))
        )
        q = float(rng.uniform(0.2, 0.999)) if i < n - 1 else 1 - 1e-5
        ang = float(rng.uniform(0, 180))
        fac = (1 - q) / (1 + q)
        out.append(
            (
                "sie",
                al.mp.Isothermal(
                    centre=c,
                    ell_comps=(
                        fac * math.sin(2 * math.radians(ang)),
                        fac * math.cos(2 * math.radians(ang)),
                    ),
                    einstein_radius=float(rng.uniform(0.3, 3)),
                ),
            )
        )
        rs = float(10 ** rng.uniform(-0.5, 2.2))
        out.append(
            ("dpie0", al.mp.dPIEMassB0Sph(centre=c, ra=0.0, rs=rs, b0=float(rng.uniform(0.02, 3))))
        )
        ra = rs * float(10 ** rng.uniform(-3, math.log10(0.6)))
        out.append(
            ("dpiec", al.mp.dPIEMassB0Sph(centre=c, ra=ra, rs=rs, b0=float(rng.uniform(0.05, 25))))
        )
        out.append(
            (
                "nfw",
                al.mp.NFWSph(
                    centre=c,
                    kappa_s=float(rng.uniform(0.05, 0.5)),
                    scale_radius=float(10 ** rng.uniform(0, 2.3)),
                ),
            )
        )
    return out


def scale_of(tag, p):
    if tag in ("sis", "sie"):
        return float(p.einstein_radius)
    if tag == "dpie0":
        return float(p.rs)
    if tag == "dpiec":
        return float(p.ra)
    return float(p.scale_radius)


def exact(tag, p, X):
    """Exact deflection (mpmath) at fp points X (N,2); NaN at the centre of a zero-core profile (undefined)."""
    cy, cx = mp.mpf(float(p.centre[0])), mp.mpf(float(p.centre[1]))
    out = np.full(X.shape, np.nan)
    for i, (y, x) in enumerate(X):
        dy, dx = mp.mpf(float(y)) - cy, mp.mpf(float(x)) - cx
        r = mp.sqrt(dy * dy + dx * dx)
        if tag == "sis":
            if r == 0:
                continue
            b = mp.mpf(float(p.einstein_radius))
            ay, ax = b * dy / r, b * dx / r
        elif tag == "sie":
            q, ang = conv.axis_ratio_and_angle_from(ell_comps=p.ell_comps)
            q, ph = mp.mpf(float(q)), mp.radians(mp.mpf(float(ang)))
            cs_, sn = mp.cos(ph), mp.sin(ph)
            xr, yr = cs_ * dx + sn * dy, -sn * dx + cs_ * dy
            psi = mp.sqrt(q * q * xr * xr + yr * yr)
            if psi == 0:
                continue
            s = mp.sqrt(1 - q * q)
            f = 2 * (mp.mpf(float(p.einstein_radius)) / (1 + q)) * q / s
            ayr, axr = f * mp.atanh(s * yr / psi), f * mp.atan(s * xr / psi)
            ay, ax = sn * axr + cs_ * ayr, cs_ * axr - sn * ayr
        elif tag in ("dpie0", "dpiec"):
            ra, rs, b0 = mp.mpf(float(p.ra)), mp.mpf(float(p.rs)), mp.mpf(float(p.b0))
            if r == 0 and ra == 0:
                continue
            fac = (
                b0
                * rs
                / (rs - ra)
                * (1 / (mp.sqrt(r * r + ra * ra) + ra) - 1 / (mp.sqrt(r * r + rs * rs) + rs))
            )
            ay, ax = fac * dy, fac * dx
        else:
            ks, rs = mp.mpf(float(p.kappa_s)), mp.mpf(float(p.scale_radius))
            if r == 0:
                ay = ax = mp.mpf(0)
            else:
                xx = r / rs
                if xx < 1:
                    h = mp.log(xx / 2) + mp.acosh(1 / xx) / mp.sqrt(1 - xx * xx)
                elif xx > 1:
                    h = mp.log(xx / 2) + mp.acos(1 / xx) / mp.sqrt(xx * xx - 1)
                else:
                    h = mp.log(mp.mpf(0.5)) + 1
                a = 4 * ks * rs * h / xx
                ay, ax = a * dy / r, a * dx / r
        out[i] = [float(ay), float(ax)]
    return out


def lib_np(p, X):
    with np.errstate(all="ignore"):
        return np.asarray(p.deflections_yx_2d_from(grid=al.Grid2DIrregular(X)), float)


def lib_jax_fn(p):
    return jax.jit(
        lambda X: jnp.asarray(
            p.deflections_yx_2d_from(grid=aa.Grid2DIrregular(values=X), xp=jnp).array
        )
    )


def params_of(p):
    return jax.tree_util.tree_map(jnp.asarray, SJ.params_from_profiles([p], xp=np))


def B_defl(p, X, workarounds):
    SJ.set_centre_workarounds(workarounds)
    try:
        # eager (no jit): jax.jit caches traces by function identity, so a jitted defl_B would ignore the switch
        return np.asarray(SJ.defl_B(params_of(p), jnp.asarray(X)))
    finally:
        SJ.set_centre_workarounds(False)


def noise_new(tag, p, r, bnd):
    fam = SJ.FAMILY_OF[type(p).__name__]
    return np.asarray(SJ.noise_point(fam, params_of(p)[fam], jnp.asarray(r)[None], bnd))[0]


def noise_old(tag, p, r, bnd, repaired):
    """The phase-3 per-point noise (eps_parts formulas at distance r; repaired = backend B's cap)."""
    fam = SJ.FAMILY_OF[type(p).__name__]
    par = params_of(p)[fam]
    r = np.asarray(r, float)
    if fam == "sis":
        return 8 * EPS * float(p.einstein_radius) + 0 * r
    if fam == "sie":
        CA = float(bnd.sie_C(par, {})[2][0])
        q = float(par["q"][0])
        with np.errstate(divide="ignore"):
            return 2 * CA * 1e-16 / (q * q * r * r) + 16 * EPS * CA
    if fam == "dpie":
        nz = np.asarray(
            SJ._dpie_noise(
                jnp.asarray(r),
                par["ra"][0],
                par["rs"][0],
                par["b0"][0],
                bnd._dpie_A_max(par, {})[0],
            )
        )
    else:
        nz = np.asarray(
            SJ._nfw_noise(
                jnp.asarray(r), par["rs"][0], par["ks"][0] * par["rs"][0], bnd.t["nfw_a_u_cut"]
            )
        )
    return np.minimum(nz, SJ.NOISE_CAP) if repaired else nz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-prof", type=int, default=6)
    a = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(20261129 + 4)
    tables = SJ.build_tables()
    bnd = SJ.Bounds(tables, mode="jax", repaired=True)
    profs = profiles(rng, a.n_prof)
    dirs = np.array([[math.sin(t), math.cos(t)] for t in (0.3, 1.9, 4.4)])
    r_near = np.concatenate([[0.0], 10 ** np.linspace(-12, -3, 40)])
    fam_rows = {}
    lines = []

    def log(m):
        print(m, flush=True)
        lines.append(m)

    for tag, p in profs:
        c = np.asarray(p.centre, float)
        sc = scale_of(tag, p)
        r_far = sc * 10 ** np.linspace(-3, 3, 60)
        rr = np.concatenate([r_near, r_far])
        X = (c[None, None] + rr[:, None, None] * dirs[None]).reshape(-1, 2)
        dv = X - c
        rcode = np.hypot(*dv.T)  # what the code sees
        ex = exact(tag, p, X)
        ln = lib_np(p, X)
        lj = np.asarray(lib_jax_fn(p)(jnp.asarray(X)))
        bn = B_defl(p, X, False)
        bo = B_defl(p, X, True)
        nn = noise_new(tag, p, rcode, bnd)
        no_lib = noise_old(tag, p, rcode, bnd, repaired=False)
        no_B = noise_old(tag, p, rcode, bnd, repaired=True)
        centre = rcode == 0
        defined = np.all(np.isfinite(ex), 1)
        err = lambda A: np.hypot(*(A - ex).T)
        e_ln, e_lj, e_bn, e_bo = err(ln), err(lj), err(bn), err(bo)
        near = (rcode > 0) & (rcode <= 1e-3) & defined
        allr = (rcode > 0) & defined
        amp = np.nanmax(np.hypot(*ex[allr].T)) if allr.any() else 1.0

        def mx(v, m):
            v = np.where(m, v, np.nan)
            return float(np.nanmax(v)) if np.isfinite(v).any() else float("nan")

        # JAX gradients at the centre (library and B_new): d alpha / d x
        gl = jax.jacfwd(lambda z: lib_jax_fn(p)(z[None])[0])(jnp.asarray(c))
        SJ.set_centre_workarounds(False)
        gb = jax.jacfwd(lambda z: SJ.defl_B(params_of(p), z[None])[0])(jnp.asarray(c))
        row = {
            "class": type(p).__name__,
            "centre": c.tolist(),
            "scale": sc,
            "lib_np_at_centre": ln[centre].tolist(),
            "lib_jax_at_centre": lj[centre].tolist(),
            "B_new_at_centre": bn[centre].tolist(),
            "B_old_at_centre": bo[centre].tolist(),
            "B_old_finite_at_centre": bool(np.all(np.isfinite(bo[centre]))),
            "lib_grad_finite_at_centre": bool(np.all(np.isfinite(np.asarray(gl)))),
            "B_new_grad_finite_at_centre": bool(np.all(np.isfinite(np.asarray(gb)))),
            # errors against the exact closed form, near (0 < r <= 1e-3") and over all radii
            "lib_np_err_near_max": mx(e_ln, near),
            "lib_np_err_rel_near_max": mx(e_ln / np.maximum(np.hypot(*ex.T), 1e-300), near),
            "lib_jax_err_near_max": mx(e_lj, near),
            "B_new_err_near_max": mx(e_bn, near),
            "B_old_err_near_max": mx(e_bo, near),
            "lib_np_err_all_max": mx(e_ln, allr),
            "B_new_err_all_max": mx(e_bn, allr),
            # noise models: max error / noise (> 1 = the noise model fails)
            "lib_np_over_noise_new": mx(e_ln / nn, allr),
            "lib_jax_over_noise_new": mx(e_lj / nn, allr),
            "B_new_over_noise_new": mx(e_bn / nn, allr),
            "lib_np_over_noise_old_uncapped": mx(e_ln / no_lib, allr),
            "B_old_over_noise_old_capped": mx(e_bo / no_B, allr),
            # B (phase 4) vs the library, everywhere incl. the centre
            "B_new_minus_lib_np_max": float(np.nanmax(np.hypot(*(bn - ln).T))),
            "B_new_minus_lib_np_rel_max": mx(
                np.hypot(*(bn - ln).T) / np.maximum(np.hypot(*ln.T), 1e-300), allr
            ),
            "lib_jax_minus_lib_np_max": float(np.nanmax(np.hypot(*(lj - ln).T))),
            "B_old_minus_lib_np_near_max": mx(np.hypot(*(bo - ln).T), near),
            "amplitude": float(amp),
            "noise_new_range": [float(nn[allr].min()), float(nn[allr].max())],
        }
        # the old SIE regulariser: B_old error at the smallest radii
        if tag == "sie":
            row["B_old_err_at_1e-8"] = mx(e_bo, (rcode > 5e-9) & (rcode < 2e-8))
            row["lib_err_at_1e-8"] = mx(e_ln, (rcode > 5e-9) & (rcode < 2e-8))
        fam_rows.setdefault(tag, []).append(row)
    summ = {}
    for tag, rows in fam_rows.items():
        g = lambda k, f=max: f(r[k] for r in rows if r[k] == r[k])
        summ[tag] = {
            "profiles": len(rows),
            "lib_np_at_centre_max_abs": max(
                float(np.nanmax(np.abs(r["lib_np_at_centre"]))) for r in rows
            ),
            "lib_jax_at_centre_max_abs": max(
                float(np.nanmax(np.abs(r["lib_jax_at_centre"]))) for r in rows
            ),
            "B_new_at_centre_max_abs": max(
                float(np.nanmax(np.abs(r["B_new_at_centre"]))) for r in rows
            ),
            "B_old_finite_at_centre_all": all(r["B_old_finite_at_centre"] for r in rows),
            "lib_grad_finite_at_centre_all": all(r["lib_grad_finite_at_centre"] for r in rows),
            "B_new_grad_finite_at_centre_all": all(r["B_new_grad_finite_at_centre"] for r in rows),
            "lib_np_err_near_max": g("lib_np_err_near_max"),
            "lib_np_err_rel_near_max": g("lib_np_err_rel_near_max"),
            "lib_jax_err_near_max": g("lib_jax_err_near_max"),
            "B_new_err_near_max": g("B_new_err_near_max"),
            "B_old_err_near_max": g("B_old_err_near_max"),
            "lib_np_over_noise_new": g("lib_np_over_noise_new"),
            "lib_jax_over_noise_new": g("lib_jax_over_noise_new"),
            "B_new_over_noise_new": g("B_new_over_noise_new"),
            "lib_np_over_noise_old_uncapped": g("lib_np_over_noise_old_uncapped"),
            "B_old_over_noise_old_capped": g("B_old_over_noise_old_capped"),
            "B_new_minus_lib_np_max": g("B_new_minus_lib_np_max"),
            "B_new_minus_lib_np_rel_max": g("B_new_minus_lib_np_rel_max"),
            "lib_jax_minus_lib_np_max": g("lib_jax_minus_lib_np_max"),
            "B_old_minus_lib_np_near_max": g("B_old_minus_lib_np_near_max"),
        }
        if tag == "sie":
            summ[tag]["B_old_err_at_1e-8_max"] = g("B_old_err_at_1e-8")
            summ[tag]["lib_err_at_1e-8_max"] = g("lib_err_at_1e-8")
        s = summ[tag]
        log(
            f"[centre p4] {tag}: lib(np/jax) at centre |a| <= {s['lib_np_at_centre_max_abs']:.1e}/{s['lib_jax_at_centre_max_abs']:.1e}, "
            f"B_new {s['B_new_at_centre_max_abs']:.1e}, B_old finite {s['B_old_finite_at_centre_all']}, grads finite lib/B "
            f'{s["lib_grad_finite_at_centre_all"]}/{s["B_new_grad_finite_at_centre_all"]}; err vs exact (0<r<=1e-3") lib_np '
            f"{s['lib_np_err_near_max']:.1e} (rel {s['lib_np_err_rel_near_max']:.1e}) lib_jax {s['lib_jax_err_near_max']:.1e} "
            f"B_new {s['B_new_err_near_max']:.1e} B_old {s['B_old_err_near_max']:.1e}; err/noise_p4 lib_np "
            f"{s['lib_np_over_noise_new']:.2g} lib_jax {s['lib_jax_over_noise_new']:.2g} B_new {s['B_new_over_noise_new']:.2g}; "
            f"|B_new - lib| {s['B_new_minus_lib_np_max']:.1e} (rel {s['B_new_minus_lib_np_rel_max']:.1e}); |lib_jax - lib_np| "
            f"{s['lib_jax_minus_lib_np_max']:.1e}"
        )
    out = {
        "summary": summ,
        "rows": fam_rows,
        "r_near": r_near.tolist(),
        "wall_s": time.time() - t0,
        "pyautogalaxy": __import__("subprocess")
        .run(
            ["git", "-C", __import__("_paths").GALAXY_REPO, "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
        )
        .stdout.strip(),
    }
    OUT.write_text(json.dumps(out, indent=1, default=float))
    worst_new = max(
        max(s["lib_np_over_noise_new"], s["lib_jax_over_noise_new"], s["B_new_over_noise_new"])
        for s in summ.values()
    )
    with open(cs.RESULTS / "_progress_certified_jax.md", "a") as fh:
        fh.write(
            f"- {time.strftime('%H:%M')} [{out['pyautogalaxy']}] centre test (test_centre_p4.py, {sum(len(v) for v in fam_rows.values())} "
            f"profiles): worst impl error / phase-4 noise = {worst_new:.3g}; per family: "
            + "; ".join(
                f"{k} |B-lib| {v['B_new_minus_lib_np_max']:.1e}, lib err near {v['lib_np_err_near_max']:.1e}"
                for k, v in summ.items()
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
