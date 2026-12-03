"""Phase 8 (2026-12-02) timings: (1) the elliptical-NFW kernel per call (values and jacfwd) against the library HK24 and
the spherical NFW family; (2) per-source solves on nfwe_cluster m00 and nfwe_real_a2744 m00 (certified configurations and
the library PointSolver), with time_phase7's harness (5 warm-ups + median of 20 synchronised calls; the 1-minute load is
polled until < 2 for up to --max-wait s before each item, load before / after recorded).

usage: python time_phase8.py kernel
       python time_phase8.py solve --cfgs label=cfg,... [--cases nfwe_cluster,nfwe_real_a2744] [--skip-library]
Writes results/phase8/timing_phase8.json.
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import argparse
import json
import multiprocessing as mpc
import os
import sys
import time

import numpy as np
import jax
import jax.numpy as jnp

import cases as cs
import solver_certified_jax as SJ
import run_certified_jax as R
import time_certified_jax as T
import time_phase6 as T6

OUT = cs.RESULTS / "phase8" / "timing_phase8.json"
_T6_PROBLEMS_OF = T6.problems_of


def problems_of(case):
    if case.startswith("nfwe_"):
        import cases_nfwe as C8

        return [p for p in C8.load(case) if p.label.startswith(f"{case}/m00/")]
    if case == "a2744":
        import cases_phase7 as C7

        return [p for p in C7.load("real_a2744_ell") if p.label.startswith("real_a2744_ell/m00/")]
    return _T6_PROBLEMS_OF(case)


def _lib_worker(case, scale, S, q):
    T6.problems_of = problems_of
    T6._lib_worker(case, scale, S, q)


def _save(rows, what):
    old = json.loads(OUT.read_text()) if OUT.exists() else []
    OUT.write_text(
        json.dumps(
            old
            + [
                {
                    "run": time.strftime("%Y-%m-%d %H:%M"),
                    "what": what,
                    "waited_s": T6.STATE["waited"],
                    "rows": rows,
                }
            ],
            indent=1,
            default=float,
        )
    )


def kernel(max_wait, N=20000):
    """us per point: values and jacfwd (vmap) of nfw_defl_j, nfw_defl (plain stable kernel), the library HK24 (NumPy and
    jax.numpy), the solver's spherical NFW (defl_B, family nfw); points log-uniform 1e-3 .. 1e2 r_s, q 0.5."""
    import autolens as al
    import nfw_elliptical as NE
    import nfw_elliptical_jac as NJ

    rng = np.random.default_rng(1)
    r = 10 ** rng.uniform(-3, 2, N) * 10.0
    t = rng.uniform(0, 2 * np.pi, N)
    X = np.stack([r * np.sin(t), r * np.cos(t)], 1)
    Xj = jnp.asarray(X)
    prof = al.mp.NFW(centre=(0.0, 0.0), ell_comps=(0.1, 0.2), kappa_s=0.2, scale_radius=10.0)
    pc = NE.params_of(prof)
    P = [
        jnp.asarray([pc["c"]]),
        jnp.asarray([pc["q"]]),
        jnp.asarray([pc["phi"]]),
        jnp.asarray([pc["ks"]]),
        jnp.asarray([pc["rs"]]),
    ]
    sph = jax.tree_util.tree_map(
        jnp.asarray,
        SJ.params_from_profiles(
            [al.mp.NFWSph(centre=(0.0, 0.0), kappa_s=0.2, scale_radius=10.0)], xp=np
        ),
    )
    f_j = jax.jit(lambda X: NJ.nfw_defl_j(*P, X)[0])
    f_p = jax.jit(lambda X: NE.nfw_defl(*P, X)[0])
    f_s = jax.jit(lambda X: SJ.defl_B(sph, X))
    f_lj = jax.jit(lambda X: prof.deflections_yx_2d_from(grid=al.Grid2DIrregular(X), xp=jnp).array)
    J_j = jax.jit(jax.vmap(jax.jacfwd(lambda x: NJ.nfw_defl_j(*P, x[None])[0, 0])))
    J_p = jax.jit(jax.vmap(jax.jacfwd(lambda x: NE.nfw_defl(*P, x[None])[0, 0])))
    J_s = jax.jit(jax.vmap(jax.jacfwd(lambda x: SJ.defl_B(sph, x[None])[0])))
    J_lj = jax.jit(
        jax.vmap(
            jax.jacfwd(
                lambda x: prof.deflections_yx_2d_from(
                    grid=al.Grid2DIrregular(x[None]), xp=jnp
                ).array[0]
            )
        )
    )
    items = [
        ("values: nfw_defl_j (phase-8 family)", f_j),
        ("values: nfw_defl (plain stable kernel)", f_p),
        ("values: spherical NFW family (defl_B)", f_s),
        ("values: library HK24, jax.numpy, jit", f_lj),
        ("jacfwd: nfw_defl_j (Keeton quadrature for xi < 2)", J_j),
        ("jacfwd: nfw_defl (plain kernel)", J_p),
        ("jacfwd: spherical NFW family", J_s),
        ("jacfwd: library HK24, jax.numpy", J_lj),
    ]
    rows = []
    for name, f in items:
        Lb = T6.wait_quiet(max_wait)
        row = {"item": name, "N": N, "load_before": Lb}
        row.update(T.timed(f, (Xj,)))
        row["us_per_point"] = 1e3 * row["median_ms"] / N
        row["load_after"] = os.getloadavg()[0]
        print(json.dumps(row), flush=True)
        rows.append(row)
    Lb = T6.wait_quiet(max_wait)
    t0 = time.perf_counter()
    for _ in range(5):
        np.asarray(prof.deflections_yx_2d_from(grid=al.Grid2DIrregular(X)))
    rows.append(
        {
            "item": "values: library HK24, NumPy",
            "N": N,
            "load_before": Lb,
            "us_per_point": 1e6 * (time.perf_counter() - t0) / 5 / N,
            "load_after": os.getloadavg()[0],
        }
    )
    print(json.dumps(rows[-1]), flush=True)
    # share of the jacfwd points that take the quadrature branch (xi < 2) at this sampling
    rows.append(
        {
            "item": "share of points with xi < 2 (quadrature Jacobian)",
            "value": float(np.mean(r / 10.0 < 2.0)),
        }
    )
    _save(rows, "kernel")


def solve(cfgs, cases, max_wait, lib_limit, skip_library):
    import run_phase7 as R7

    tables = SJ.build_tables()
    cfgs = [c.split("=", 1) for c in cfgs.split(",")]
    rows = []
    for case in cases.split(","):
        grp = problems_of(case)
        scale = R.START[grp[0].meta["scale"]]
        R._RATIO.clear()
        for label, cname in cfgs:
            cj = R7.make_cj(cname, grp[0].field, scale)
            model, info = cj.model_from_lensmap(grp[0].lensmap)
            for S in sorted({1, len(grp)}):
                Lb = T6.wait_quiet(max_wait)
                sub = grp[:S]
                src = {
                    "beta": jnp.asarray(np.array([p.beta for p in sub])),
                    "ratio": jnp.asarray([R.ratio_of(p.lensmap)[0] for p in sub]),
                }
                row = {
                    "case": case,
                    "solver": f"certified JAX B ({label})",
                    "config": cname,
                    "S": S,
                    "load_before": Lb,
                    "n_profiles": info["n_profiles"],
                }
                row.update(T.timed(lambda m, s_: cj.solve(m, s_, info), (model, src)))
                out = cj.solve(model, src, info)
                row["slots_K"] = int(np.asarray(out["slots_K"])[0])
                row["flagged"] = [
                    bool(v)
                    for v in (np.asarray(out["overflow"]) | (np.asarray(out["n_unresolved"]) > 0))
                ]
                row["per_source_ms"] = row["median_ms"] / S
                row["load_after"] = os.getloadavg()[0]
                print(json.dumps(row), flush=True)
                rows.append(row)
            jax.clear_caches()
        if skip_library:
            continue
        kind = grp[0].meta["scale"]
        for sname, sc in T6.LIB_SCALE[kind].items():
            if sname != "production":
                continue
            for S in sorted({1, len(grp)}):
                Lb = T6.wait_quiet(max_wait)
                row = {
                    "case": case,
                    "solver": f'library PointSolver JAX ({sname} {sc}")',
                    "scale": sc,
                    "S": S,
                    "load_before": Lb,
                }
                ctx = mpc.get_context("spawn")
                q = ctx.Queue()
                pr = ctx.Process(target=_lib_worker, args=(case, sc, S, q))
                t0 = time.time()
                pr.start()
                res = None
                while pr.is_alive() and time.time() - t0 < lib_limit + 300:
                    try:
                        res = q.get(timeout=5)
                        break
                    except Exception:
                        pass
                if res is None:
                    pr.terminate()
                    pr.join(10)
                    res = {"abandoned": f"no result after {time.time() - t0:.0f} s"}
                else:
                    pr.join(30)
                row.update(res)
                row["load_after"] = os.getloadavg()[0]
                print(json.dumps(row), flush=True)
                rows.append(row)
                if "abandoned" in res and S == 1:
                    break
    _save(rows, "solve")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what")
    ap.add_argument("--cfgs", default=None)
    ap.add_argument("--cases", default="nfwe_cluster,nfwe_real_a2744")
    ap.add_argument("--max-wait", type=float, default=1800)
    ap.add_argument("--lib-compile-limit", type=float, default=600)
    ap.add_argument("--skip-library", action="store_true")
    a = ap.parse_args()
    if a.what == "kernel":
        kernel(a.max_wait)
    else:
        solve(a.cfgs, a.cases, a.max_wait, a.lib_compile_limit, a.skip_library)


if __name__ == "__main__":
    main()
