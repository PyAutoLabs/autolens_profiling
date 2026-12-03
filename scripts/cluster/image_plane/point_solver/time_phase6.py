"""Phase 6 (2026-11-30): copy of time_phase4.py with the cases galaxy, viz_cluster, pandora, ell_cluster_unseen (model m00,
2 sources at z 1 ... its first model's sources) and smacs (ell_wild_smacs model m33, 2 sources); --cfg = the frozen
configuration, --nocut = the phase-5 configuration (labels below say so). Writes results/phase6/timing_phase6.json and
appends to results/_progress_phase6.md.

Original docstring (phase 4) timings in ONE block: certified JAX solver (final configuration, and without the member-centre
test) and the library triangle PointSolver (JAX) at production and fine scale, same harness as
time_certified_jax.py (5 warm-ups, median of 20 synchronised calls, fp64 CPU, warm).

usage: python time_phase4.py --cfg K128_s0.01_ck_kn32_cc64_sr4_cr256_mf0.1_p4 --nocut K128_s0.01_kn32_mf0.1_p4
                             [--max-wait 1800] [--lib-compile-limit 600]

Load rule: before every timed item the 1-minute load is polled until it is below 2 (the waiting time is shared,
at most --max-wait seconds over the whole block; after that items run at whatever load there is, and the load is
recorded). The load before and after each item is stored. One source (S = 1) and all of the model's sources
(S = number of sources). The library solves one source per call; for S > 1 the per-source function is
jax.vmap'ed over the sources inside one jit (falls back to a Python loop over jitted single-source calls, recorded
as mode). Library scales: production 0.2" galaxy / 1.0" cluster, fine 0.05" / 0.25" (the project's baseline).
Pandora's tracer has string leaves, so it is closed over as a constant (as grid_lib.time_jax does). A library
compile longer than --lib-compile-limit seconds is abandoned for that case (recorded) and the block moves on.

Writes results/certified_jax/timing_phase4.json and appends to results/_progress_certified_jax.md.
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import argparse
import json
import multiprocessing as mpc
import os
import subprocess
import sys
import time

import numpy as np

import solver_certified_jax as SJ
import jax
import jax.numpy as jnp

import run_certified_jax as R
import time_certified_jax as T

LIB_SCALE = {
    "galaxy": {"production": 0.2, "fine": 0.05},
    "cluster": {"production": 1.0, "fine": 0.25},
}
STATE = {"waited": 0.0}


def wait_quiet(max_wait, thr=2.0):
    t0 = time.time()
    while os.getloadavg()[0] >= thr and STATE["waited"] + (time.time() - t0) < max_wait:
        time.sleep(10)
    STATE["waited"] += time.time() - t0
    return os.getloadavg()[0]


def problems_of(case):
    if case == "ell_cluster_unseen":
        import cases_elliptical as ce

        probs, _ = ce.load_set_e(case)
        return [
            p
            for p in probs
            if p.label.startswith("ell_cluster_unseen/m00/") and p.meta["redshift"] == 1.0
        ]
    if case == "smacs":
        import cases_elliptical as ce

        probs, _ = ce.load_set_e("ell_wild_smacs")
        return [p for p in probs if p.label.startswith("ell_wild_smacs/m33/")]
    probs, _ = R.load_set(case)
    grp = R.group_by_model(probs)[0]
    if case == "pandora":
        grp = [p for p in grp if "rand_" not in p.label][:7]
    return grp


def _lib_worker(case, scale, S, q):
    """Library timing in a child process (so a too-long compile can be abandoned)."""
    try:
        sys.path.insert(0, T.GRID_LIB)
        import grid_lib as gl
        from autolens.jax import register_tracer_classes

        grp = problems_of(case)[:S]
        p = grp[0]
        tracer = p.lensmap.raw_tracer
        register_tracer_classes(tracer)
        solver, _ = gl.make_solver(
            scale, p.field["size"], 0.001, 0.1, tuple(p.field["origin"]), use_jax=True
        )
        z = float(p.lensmap.source_redshift)
        betas = jnp.asarray(np.array([q_.beta for q_ in grp]), dtype=jnp.float64)

        def one(tr, beta):
            out = solver.solve(
                tracer=tr, source_plane_coordinate=(beta[0], beta[1]), plane_redshift=z
            )
            return jnp.asarray(out.array if hasattr(out, "array") else out)

        mode = "pytree"
        try:
            jax.tree_util.tree_flatten(tracer)
            leaves = jax.tree_util.tree_leaves(tracer)
            if any(isinstance(l, (str, bytes)) for l in leaves):
                raise TypeError("string leaves")
            arg = tracer
            fone = one
        except TypeError:
            mode = "closed over"
            arg = None
            fone = lambda _, beta: one(tracer, beta)
        if S == 1:
            f = jax.jit(lambda a, b: fone(a, b[0]))
            smode = "single"
        else:
            f = jax.jit(lambda a, b: jax.vmap(lambda bb: fone(a, bb))(b))
            smode = "vmap"
        t0 = time.perf_counter()
        try:
            jax.block_until_ready(f(arg, betas))
        except Exception as e:  # vmap not supported: loop over jitted single calls
            g1 = jax.jit(lambda a, b: fone(a, b))
            f = lambda a, b: [g1(a, bb) for bb in b]
            smode = f"loop ({type(e).__name__})"
            t0 = time.perf_counter()
            jax.block_until_ready(f(arg, betas))
        compile_s = time.perf_counter() - t0
        for _ in range(5):
            jax.block_until_ready(f(arg, betas))
        ts = []
        for _ in range(20):
            t = time.perf_counter()
            jax.block_until_ready(f(arg, betas))
            ts.append(time.perf_counter() - t)
        res = f(arg, betas)
        q.put(
            {
                "compile_s": compile_s,
                "median_ms": 1e3 * float(np.median(ts)),
                "p10_ms": 1e3 * float(np.percentile(ts, 10)),
                "p90_ms": 1e3 * float(np.percentile(ts, 90)),
                "n_calls": 20,
                "mode": mode,
                "S_mode": smode,
                "per_source_ms": 1e3 * float(np.median(ts)) / S,
            }
        )
    except Exception as e:
        q.put({"error": f"{type(e).__name__}: {e}"[:500]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--nocut", required=True)
    ap.add_argument("--cases", default="galaxy,viz_cluster,pandora,ell_cluster_unseen,smacs")
    ap.add_argument("--max-wait", type=float, default=1800)
    ap.add_argument("--lib-compile-limit", type=float, default=600)
    ap.add_argument("--skip-library", action="store_true")
    ap.add_argument(
        "--out",
        default=None,
        help="output JSON (default results/cluster/image_plane/point_solver/certified_jax/timing_phase4.json); dry runs elsewhere",
    )
    a = ap.parse_args()
    commit = subprocess.run(
        ["git", "-C", __import__("_paths").GALAXY_REPO, "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    tables = SJ.build_tables()
    rows = []
    t_block = time.strftime("%H:%M")
    for case in a.cases.split(","):
        grp = problems_of(case)
        scale = R.START[grp[0].meta["scale"]]
        R._RATIO.clear()
        for label, cname in (("phase 6 frozen", a.cfg), ("phase 5", a.nocut)):
            K, s_stop, opts = R.parse_config(cname)
            cj = SJ.CertifiedJax(
                grp[0].field, scale, s_stop=s_stop, K=K, backend="B", tables=tables, **opts
            )
            model, info = cj.model_from_lensmap(grp[0].lensmap)
            for S in sorted({1, len(grp)}):
                Lb = wait_quiet(a.max_wait)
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
                row["per_source_ms"] = row["median_ms"] / S
                row["load_after"] = os.getloadavg()[0]
                print(json.dumps(row), flush=True)
                rows.append(row)
        if a.skip_library:
            continue
        kind = grp[0].meta["scale"]
        for sname, sc in LIB_SCALE[kind].items():
            for S in sorted({1, len(grp)}):
                Lb = wait_quiet(a.max_wait)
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
                # compile limit + generous time for 25 timed calls
                while pr.is_alive() and time.time() - t0 < a.lib_compile_limit + 300:
                    try:
                        res = q.get(timeout=5)
                        break
                    except Exception:
                        pass
                if res is None:
                    pr.terminate()
                    pr.join(10)
                    res = {
                        "abandoned": f"no result after {time.time() - t0:.0f} s (compile limit {a.lib_compile_limit:.0f} s + 300 s)"
                    }
                else:
                    pr.join(30)
                row.update(res)
                row["load_after"] = os.getloadavg()[0]
                print(json.dumps(row), flush=True)
                rows.append(row)
                if "abandoned" in res and S == 1:
                    break
    import run_phase6 as R6

    out_path = R6.OUT / "timing_phase6.json" if a.out is None else __import__("pathlib").Path(a.out)
    old = json.loads(out_path.read_text()) if out_path.exists() else []
    out_path.write_text(
        json.dumps(
            old
            + [
                {
                    "run": time.strftime("%Y-%m-%d %H:%M"),
                    "start": t_block,
                    "pyautogalaxy": commit,
                    "waited_s": STATE["waited"],
                    "rows": rows,
                }
            ],
            indent=1,
            default=float,
        )
    )
    lb = [r["load_before"] for r in rows]
    la = [r["load_after"] for r in rows]
    if a.out is None:
        R6.progress(
            f"[{commit}] timing_phase6 block {t_block}-{time.strftime('%H:%M')}: {len(rows)} items, load before {min(lb):.1f}-{max(lb):.1f}, "
            f"after {min(la):.1f}-{max(la):.1f}, waited {STATE['waited']:.0f} s for load < 2"
        )


if __name__ == "__main__":
    main()
