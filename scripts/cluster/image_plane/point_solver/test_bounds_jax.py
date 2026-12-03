"""Property tests for the JAX bounds (solver_certified_jax.Bounds) and the deflection backends.

usage: python test_bounds_jax.py [--n-tri 4000] [--skip-backend]

1. Backend B vs the library (NumPy) and backend A (library under jit, xp=jnp) vs NumPy: random profiles
   of every supported family plus every profile of the five tuning cases; max |difference| at points
   with r > 1e-3 x the profile scale (target ~1e-10") and, separately, closer in.
2. Noise models: |alpha_B - alpha_exact| <= min(noise_lib, NOISE_CAP) and |alpha_lib - alpha_exact| <=
   noise_lib for dPIE (zero-core and cored) and NFW, exact = mpmath (30 digits), radii 1e-9 ... 1e3 scales.
3. Bound property test per family (bound_mode "jax"): thousands of random equilateral triangles of random
   orientation, side s / scale log-uniform in [1e-4, 3], 30 % containing the profile centre, the rest
   at gap (d) / scale log-uniform in [1e-4, 30]. True interpolation error = max over a dense barycentric
   grid (325 points incl. edges and vertices) of |alpha_B(x) - sum_i lambda_i alpha_B(v_i)|; violation if
   it exceeds eps_p (no noise) + 1e-13 x amplitude (fp64 round-off of the sampled error itself).
4. Loosening: eps_jax / eps_bounds.py on the same triangles (bounds.py ProfileBound.eps, mode full).

Writes results/certified_jax_property.json and appends to results/_progress_certified_jax.md.
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import argparse
import json
import math
import time

import numpy as np

import solver_certified_jax as SJ
import bounds as B
import jax
import jax.numpy as jnp

import autolens as al
import cases as cs

OUT = cs.RESULTS / "certified_jax_property.json"


def lib_defl(prof, pts):
    with np.errstate(all="ignore"):
        return np.asarray(prof.deflections_yx_2d_from(grid=al.Grid2DIrregular(pts)), float)


def B_defl(prof, pts):
    par = SJ.params_from_profiles([prof], xp=np)
    par = jax.tree_util.tree_map(jnp.asarray, par)
    return np.asarray(SJ.defl_B(par, jnp.asarray(pts)))


def random_profiles(rng):
    out = []
    for _ in range(6):
        c = tuple(rng.uniform(-3, 3, 2))
        out.append(
            ("sis", al.mp.IsothermalSph(centre=c, einstein_radius=float(rng.uniform(0.05, 3))))
        )
        q = float(rng.uniform(0.2, 0.999))
        ang = float(rng.uniform(0, 180))
        fac = (1 - q) / (1 + q)
        ell = (fac * math.sin(2 * math.radians(ang)), fac * math.cos(2 * math.radians(ang)))
        out.append(
            (
                "sie",
                al.mp.Isothermal(
                    centre=c, ell_comps=ell, einstein_radius=float(rng.uniform(0.3, 3))
                ),
            )
        )
        rs = float(10 ** rng.uniform(-1, 2))
        out.append(
            ("dpie0", al.mp.dPIEMassB0Sph(centre=c, ra=0.0, rs=rs, b0=float(rng.uniform(0.05, 3))))
        )
        ra = rs * float(10 ** rng.uniform(-3, math.log10(0.6)))
        out.append(
            ("dpiec", al.mp.dPIEMassB0Sph(centre=c, ra=ra, rs=rs, b0=float(rng.uniform(0.05, 3))))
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
    out.append(("shear", al.mp.ExternalShear(gamma_1=0.05, gamma_2=-0.03)))
    out.append(("shear", al.mp.ExternalShear(gamma_1=-0.08, gamma_2=0.06)))
    return out


def scale_of(prof):
    n = type(prof).__name__
    if n in ("IsothermalSph", "Isothermal"):
        return float(prof.einstein_radius)
    if n.startswith("dPIE"):
        return float(prof.ra) if float(prof.ra) > 0 else float(prof.rs) * 0.01
    if n.startswith("NFW"):
        return float(prof.scale_radius)
    return 1.0


def case_profiles():
    out = []
    for case, n in (("galaxy", 1), ("simple", 1), ("viz_cluster", 1)):
        p = cs.get_problems(case, n=n)[0]
        for prof, _ in B.mass_profiles(p.lensmap):
            out.append((case, prof))
    return out


# ----------------------------------------------------------------------------- 1. backends
def check_backends(rng, profs, log):
    rows = []
    for tag, prof in profs:
        c = np.asarray(getattr(prof, "centre", (0.0, 0.0)), float)
        sc = scale_of(prof)
        u = rng.normal(size=(400, 2))
        u /= np.hypot(*u.T)[:, None]
        r_far = sc * 10 ** rng.uniform(-3, 2.5, 400)
        r_near = sc * 10 ** rng.uniform(-9, -3, 200)
        far = c + r_far[:, None] * u
        near = c + r_near[:, None] * u[:200]
        lf, ln_ = lib_defl(prof, far), lib_defl(prof, near)
        bf, bn = B_defl(prof, far), B_defl(prof, near)
        df = np.abs(lf - bf).max()
        dn = np.nanmax(np.abs(ln_ - bn)) if np.isfinite(ln_ - bn).any() else float("nan")
        rows.append(
            {
                "tag": tag,
                "class": type(prof).__name__,
                "max_abs_far": float(df),
                "max_abs_near": float(dn),
                "max_rel_far": float(
                    np.max(np.abs(lf - bf).max(1) / np.maximum(np.hypot(*lf.T), 1e-300))
                ),
            }
        )
    worst = max(r["max_abs_far"] for r in rows)
    log(
        f'backend B vs library: worst |diff| at r > 1e-3 scale = {worst:.2e}" over {len(rows)} profiles'
    )
    by = {}
    for r in rows:
        k = r["class"]
        by[k] = max(by.get(k, 0.0), r["max_abs_far"])
    log("  per class: " + ", ".join(f"{k} {v:.1e}" for k, v in by.items()))
    return {"rows": rows, "worst_far": worst, "per_class_far": by}


def check_backend_A(log):
    """Library under jit with the tracer as a pytree argument vs NumPy, and vs backend B, on the case tracers."""
    from autolens.jax import register_tracer_classes
    import autoarray as aa

    out = {}
    for case in ("galaxy", "simple", "viz_cluster"):
        p = cs.get_problems(case, n=1)[0]
        tr = p.lensmap.raw_tracer
        register_tracer_classes(tr)
        pj = p.lensmap.plane_index
        f = jax.jit(
            lambda t, X: jnp.asarray(
                t.deflections_between_planes_from(
                    grid=aa.Grid2DIrregular(values=X), plane_i=0, plane_j=pj, xp=jnp
                ).array
            )
        )
        rng = np.random.default_rng(3)
        half = p.field["size"] / 2
        X = rng.uniform(-half, half, (500, 2))
        a = np.asarray(f(tr, jnp.asarray(X)))
        n = np.asarray(
            tr.deflections_between_planes_from(grid=al.Grid2DIrregular(X), plane_i=0, plane_j=pj)
        )
        profs = [q for q, _ in B.mass_profiles(p.lensmap)]
        ratio, ok, _ = B.distance_ratio(p.lensmap, B.mass_profiles(p.lensmap))
        par = jax.tree_util.tree_map(jnp.asarray, SJ.params_from_profiles(profs, xp=np))
        b = ratio * np.asarray(SJ.defl_B(par, jnp.asarray(X)))
        out[case] = {
            "A_vs_numpy": float(np.abs(a - n).max()),
            "B_vs_numpy": float(np.abs(b - n).max()),
        }
        log(
            f'backend A (jit, pytree) vs NumPy on {case}: {out[case]["A_vs_numpy"]:.1e}"; B vs NumPy {out[case]["B_vs_numpy"]:.1e}"'
        )
    return out


# ----------------------------------------------------------------------------- 2. noise
def check_noise(log):
    import mpmath as mp

    mp.mp.dps = 30
    out = {}
    for tag, prof in (
        ("dpie0", al.mp.dPIEMassB0Sph(centre=(0.3, -0.2), ra=0.0, rs=5.0, b0=0.2)),
        ("dpiec", al.mp.dPIEMassB0Sph(centre=(0.3, -0.2), ra=0.06, rs=5.0, b0=0.2)),
        ("dpie_host", al.mp.dPIEMassB0Sph(centre=(0.0, 0.0), ra=4.0, rs=150.0, b0=20.3)),
        ("nfw", al.mp.NFWSph(centre=(0.1, 0.2), kappa_s=0.25, scale_radius=106.0)),
    ):
        c = np.asarray(prof.centre, float)
        sc = float(prof.scale_radius) if tag == "nfw" else float(prof.rs)
        radii = sc * 10 ** np.linspace(-9, 2, 300)
        ang = 0.7
        pts = c + radii[:, None] * np.array([math.sin(ang), math.cos(ang)])[None]
        dv = pts - c
        r = np.hypot(*dv.T)  # the radius the code sees (after the centre subtraction)
        if tag == "nfw":
            ks, rs = float(prof.kappa_s), float(prof.scale_radius)
            ex_a = ks * rs * B.nfw_unit_parts(r / rs)[0]
            pb = B.bound_for_profile(prof, check=False)
        else:
            ra, rs, b0 = float(prof.ra), float(prof.rs), float(prof.b0)
            K = mp.mpf(b0) * rs / (mp.mpf(rs) - ra)
            ex_a = np.array(
                [
                    float(
                        K
                        * (
                            mp.mpf(v) / (mp.sqrt(mp.mpf(v) ** 2 + ra**2) + ra)
                            - mp.mpf(v) / (mp.sqrt(mp.mpf(v) ** 2 + rs**2) + rs)
                        )
                    )
                    for v in r
                ]
            )
            pb = B.bound_for_profile(prof, check=False)
        exact = (ex_a / r)[:, None] * dv
        lib = lib_defl(prof, pts)
        bb = B_defl(prof, pts)
        nlib = pb.noise(r)
        nB = pb.noise(r, repaired=True)
        el = np.hypot(*(lib - exact).T)
        eb = np.hypot(*(bb - exact).T)
        out[tag] = {
            "lib_violations": int(np.sum(el > nlib)),
            "B_violations": int(np.sum(eb > nB)),
            "B_err_max_rel": float(np.max(eb / np.maximum(np.hypot(*exact.T), 1e-300))),
            "lib_err_over_noise_max": float(np.max(el / nlib)),
            "B_err_over_noise_max": float(np.max(eb / nB)),
            "points": len(r),
        }
        log(
            f"noise {tag}: library err > noise_lib at {out[tag]['lib_violations']}/{len(r)}; "
            f"B err > min(noise, 1e-9) at {out[tag]['B_violations']}/{len(r)} (max ratio {out[tag]['B_err_over_noise_max']:.2g})"
        )
    return out


# ----------------------------------------------------------------------------- 3/4. property test
def bary_grid(n=24):
    pts = [(i / n, j / n) for i in range(n + 1) for j in range(n + 1 - i)]
    l = np.array([(1 - a - b, a, b) for a, b in pts])
    return l  # (325, 3)


def random_triangles(rng, c, sc, n):
    s = sc * 10 ** rng.uniform(-4, math.log10(3), n)
    R = s / math.sqrt(3)
    th = rng.uniform(0, 2 * np.pi, n)
    contain = rng.uniform(size=n) < 0.3
    gap = sc * 10 ** rng.uniform(-4, math.log10(30), n)
    phi = rng.uniform(0, 2 * np.pi, n)
    # centroid: containing -> centre at a random point inside; else at distance R + gap
    dist = np.where(contain, 0.0, R + gap)
    g = c + dist[:, None] * np.stack([np.sin(phi), np.cos(phi)], 1)
    V = g[:, None, :] + R[:, None, None] * np.stack(
        [
            np.stack([np.sin(th + k * 2 * np.pi / 3), np.cos(th + k * 2 * np.pi / 3)], 1)
            for k in range(3)
        ],
        1,
    )
    if contain.any():
        lam = rng.dirichlet([1, 1, 1], contain.sum())
        inside = np.einsum("nk,nkd->nd", lam, V[contain])
        V[contain] += (c - inside)[:, None, :]
    return V, s, contain


def property_test(rng, profs, n_per, bnd, log):
    lam = bary_grid()
    res = {}
    for tag, prof in profs:
        fam = SJ.FAMILY_OF[type(prof).__name__]
        if fam == "shear":
            continue
        c = np.asarray(prof.centre, float)
        sc = scale_of(prof) if tag != "dpiec" else max(float(prof.ra), 1e-3 * float(prof.rs))
        V, s, contain = random_triangles(rng, c, sc, n_per)
        par = jax.tree_util.tree_map(jnp.asarray, SJ.params_from_profiles([prof], xp=np))
        pts = np.einsum("pk,nkd->npd", lam, V)  # (n, 325, 2)
        A = np.asarray(SJ.defl_B(par, jnp.asarray(pts.reshape(-1, 2)))).reshape(pts.shape)
        Av = np.asarray(SJ.defl_B(par, jnp.asarray(V.reshape(-1, 2)))).reshape(V.shape)
        interp = np.einsum("pk,nkd->npd", lam, Av)
        err = np.hypot(*(A - interp).transpose(2, 0, 1))
        err = np.where(np.isfinite(err), err, np.nan)
        true = np.nanmax(err, axis=1)
        # bounds (one side per triangle: evaluate per unique side by looping in chunks of equal side)
        eps_j = np.empty(n_per)
        eps_n = np.empty(n_per)
        pb = B.bound_for_profile(prof, check=False)
        g = V.mean(1)
        tot, _ = bnd.eps_parts(
            par, {}, jnp.asarray(g), jnp.asarray(V), jnp.asarray(s)
        )  # s per triangle broadcasts
        eps_j[:] = np.asarray(tot)
        dist = np.hypot(*(g - c).T)
        R = s / math.sqrt(3)
        eps_n = pb.eps(np.maximum(dist - R, 0), dist + R, R, s, mode="full")
        amp = {
            "sis": float(getattr(prof, "einstein_radius", 1.0)),
            "sie": float(getattr(prof, "einstein_radius", 1.0)),
            "dpie": float(getattr(prof, "b0", 1.0)),
            "nfw": float(getattr(prof, "kappa_s", 1.0)) * float(getattr(prof, "scale_radius", 1.0)),
        }[fam]
        tol = 1e-13 * amp
        viol = true > eps_j * (1 + 1e-9) + tol
        viol_np = true > eps_n * (1 + 1e-9) + tol
        ratio = eps_j / np.maximum(eps_n, 1e-300)
        tight = eps_j / np.maximum(true, 1e-300)
        r = res.setdefault(
            tag,
            {
                "profiles": 0,
                "triangles": 0,
                "violations": 0,
                "violations_bounds_py": 0,
                "containing": 0,
                "ratio_jax_over_np": [],
                "tight": [],
                "worst": None,
            },
        )
        r["profiles"] += 1
        r["triangles"] += n_per
        r["containing"] += int(contain.sum())
        r["violations"] += int(viol.sum())
        r["violations_bounds_py"] += int(viol_np.sum())
        r["ratio_jax_over_np"] += ratio[np.isfinite(ratio)].tolist()
        ok = np.isfinite(tight) & (true > tol * 10)
        r["tight"] += tight[ok].tolist()
        if viol.any():
            k = int(np.argmax(true / np.maximum(eps_j, 1e-300)))
            r["worst"] = {
                "true": float(true[k]),
                "eps": float(eps_j[k]),
                "s": float(s[k]),
                "contain": bool(contain[k]),
            }
    out = {}
    for tag, r in res.items():
        rat = np.array(r.pop("ratio_jax_over_np"))
        ti = np.array(r.pop("tight"))
        r["ratio_jax_over_np"] = (
            {
                "median": float(np.median(rat)),
                "p90": float(np.percentile(rat, 90)),
                "max": float(rat.max()),
                "min": float(rat.min()),
            }
            if len(rat)
            else None
        )
        r["tightness_bound_over_true"] = (
            {"median": float(np.median(ti)), "min": float(ti.min())} if len(ti) else None
        )
        out[tag] = r
        log(
            f"property {tag:<12} profiles {r['profiles']} triangles {r['triangles']} (containing centre {r['containing']}): "
            f"violations {r['violations']} (bounds.py {r['violations_bounds_py']}); eps_jax/eps_np median "
            f"{r['ratio_jax_over_np']['median']:.3g} p90 {r['ratio_jax_over_np']['p90']:.3g} max {r['ratio_jax_over_np']['max']:.3g}; "
            f"tightness median {r['tightness_bound_over_true']['median']:.3g} min {r['tightness_bound_over_true']['min']:.3g}"
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-tri", type=int, default=500, help="triangles per random profile")
    ap.add_argument("--skip-backend", action="store_true")
    ap.add_argument(
        "--workarounds",
        action="store_true",
        help="phase 4: old-library centre workarounds ON (phase-3 behaviour)",
    )
    ap.add_argument(
        "--suffix",
        default="",
        help="phase 4: output file suffix (e.g. _p4), so earlier results are kept",
    )
    a = ap.parse_args()
    global OUT
    SJ.set_centre_workarounds(a.workarounds)
    OUT = OUT.with_name(OUT.stem + a.suffix + OUT.suffix)
    lines = []

    def log(m):
        print(m, flush=True)
        lines.append(m)

    t0 = time.time()
    rng = np.random.default_rng(20261128)
    tables = SJ.build_tables()
    log(
        f"cored-isothermal M unimodal on the dense grid: {bool(tables['pie_unimodal_ok'])}; x* in "
        f"[{float(tables['pie_x_star']):.4g}, {float(tables['pie_x_star_hi']):.4g}], M_max {float(tables['pie_M_max']):.6g}"
    )
    bnd = SJ.Bounds(tables, mode="jax", repaired=True)
    profs = random_profiles(rng)
    out = {"tables": {"pie_unimodal_ok": bool(tables["pie_unimodal_ok"])}}
    if not a.skip_backend:
        cprofs = case_profiles()
        out["backend_B"] = check_backends(rng, profs + cprofs, log)
        out["backend_A"] = check_backend_A(log)
        out["noise"] = check_noise(log)
    out["property"] = property_test(rng, profs, a.n_tri, bnd, log)
    out["n_tri_per_profile"] = a.n_tri
    out["wall_s"] = time.time() - t0
    OUT.write_text(json.dumps(out, indent=1, default=float))
    tot_v = sum(r["violations"] for r in out["property"].values())
    tot_t = sum(r["triangles"] for r in out["property"].values())
    with open(cs.RESULTS / "_progress_certified_jax.md", "a") as fh:
        fh.write(
            f"- {time.strftime('%H:%M')} [{'workarounds ON' if a.workarounds else 'phase-4 code'}{(', ' + OUT.name) if a.suffix else ''}] property test: {tot_v} violations / {tot_t} triangles; "
            f"{'backend checks run' if not a.skip_backend else 'backend checks skipped'}\n"
        )


if __name__ == "__main__":
    main()
