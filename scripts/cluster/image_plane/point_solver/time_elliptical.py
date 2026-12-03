"""Task 4 (2026-11-30): static cost and warm time per source on one elliptical-host cluster model (ell_cluster_unseen m00,
the two z = 1 sources) for the phase-5 configuration, and the library triangle PointSolver (JAX) at 1.0" (production) and
0.25" (fine) in the same block. Harness as time_phase4.py (5 warm-ups, median of 20 synchronised calls, fp64 CPU; the
1-minute load is waited below 2 for at most --max-wait s over the block and recorded before and after every item).

usage: python time_elliptical.py [--model m00] [--max-wait 900]
Writes results/elliptical/timing_elliptical.json.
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

import run_certified_jax as rcj
import run_elliptical as R
import time_certified_jax as T
import time_phase4 as TP


def group(model):
    import cases_elliptical as ce

    probs, _ = ce.load_set_e("ell_cluster_unseen")
    return [p for p in probs if f"/{model}/" in p.label and p.lensmap.source_redshift == 1.0]


def _lib_worker(model, scale, S, q):
    try:
        sys.path.insert(0, T.GRID_LIB)
        import grid_lib as gl
        from autolens.jax import register_tracer_classes

        grp = group(model)[:S]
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

        f = (
            jax.jit(lambda a, b: fone(a, b[0]))
            if S == 1
            else jax.jit(lambda a, b: jax.vmap(lambda bb: one(a, bb))(b))
        )
        fone = one
        t0 = time.perf_counter()
        jax.block_until_ready(f(tracer, betas))
        compile_s = time.perf_counter() - t0
        for _ in range(5):
            jax.block_until_ready(f(tracer, betas))
        ts = []
        for _ in range(20):
            t = time.perf_counter()
            jax.block_until_ready(f(tracer, betas))
            ts.append(time.perf_counter() - t)
        q.put(
            {
                "compile_s": compile_s,
                "median_ms": 1e3 * float(np.median(ts)),
                "p10_ms": 1e3 * float(np.percentile(ts, 10)),
                "p90_ms": 1e3 * float(np.percentile(ts, 90)),
                "per_source_ms": 1e3 * float(np.median(ts)) / S,
            }
        )
    except Exception as e:
        q.put({"error": f"{type(e).__name__}: {e}"[:500]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="m00")
    ap.add_argument("--max-wait", type=float, default=900)
    a = ap.parse_args()
    commit = subprocess.run(
        ["git", "-C", __import__("_paths").GALAXY_REPO, "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    grp = group(a.model)
    rows = []
    K, s_stop, opts = rcj.parse_config(R.P5)
    cj = SJ.CertifiedJax(
        grp[0].field, 2.0, s_stop=s_stop, K=K, backend="B", tables=SJ.build_tables(), **opts
    )
    model, info = cj.model_from_lensmap(grp[0].lensmap)
    static = cj.static_cost(info["n_profiles"], S=len(grp))
    for S in sorted({1, len(grp)}):
        Lb = TP.wait_quiet(a.max_wait)
        sub = grp[:S]
        src = {
            "beta": jnp.asarray(np.array([p.beta for p in sub])),
            "ratio": jnp.asarray([rcj.ratio_of(p.lensmap)[0] for p in sub]),
        }
        row = {
            "solver": "certified JAX B (phase 5)",
            "config": R.P5,
            "S": S,
            "load_before": Lb,
            "n_profiles": info["n_profiles"],
            "structure": info["structure"]["counts"],
        }
        row.update(T.timed(lambda m, s_: cj.solve(m, s_, info), (model, src)))
        row["per_source_ms"] = row["median_ms"] / S
        row["load_after"] = os.getloadavg()[0]
        print(json.dumps(row, default=float), flush=True)
        rows.append(row)
    for sname, sc in (("production", 1.0), ("fine", 0.25)):
        for S in sorted({1, len(grp)}):
            Lb = TP.wait_quiet(a.max_wait)
            row = {
                "solver": f'library PointSolver JAX ({sname} {sc}")',
                "scale": sc,
                "S": S,
                "load_before": Lb,
            }
            ctx = mpc.get_context("spawn")
            q = ctx.Queue()
            pr = ctx.Process(target=_lib_worker, args=(a.model, sc, S, q))
            t0 = time.time()
            pr.start()
            res = None
            while pr.is_alive() and time.time() - t0 < 900:
                try:
                    res = q.get(timeout=5)
                    break
                except Exception:
                    pass
            if res is None:
                pr.terminate()
                res = {"abandoned": f"no result after {time.time() - t0:.0f} s"}
            pr.join(10)
            row.update(res)
            row["load_after"] = os.getloadavg()[0]
            print(json.dumps(row, default=float), flush=True)
            rows.append(row)
    out = {
        "run": time.strftime("%Y-%m-%d %H:%M"),
        "pyautogalaxy": commit,
        "model": a.model,
        "labels": [p.label for p in grp],
        "static_cost": static,
        "waited_s": TP.STATE["waited"],
        "rows": rows,
    }
    (R.OUT / "timing_elliptical.json").write_text(json.dumps(out, indent=1, default=float))
    R.progress(
        f"timing elliptical ({a.model}, S {len(grp)}): "
        + "; ".join(
            f"{r['solver']} S{r['S']}: {r.get('per_source_ms', float('nan')):.2f} ms/src (load {r['load_before']:.1f}-{r['load_after']:.1f})"
            for r in rows
        )
    )


if __name__ == "__main__":
    main()
