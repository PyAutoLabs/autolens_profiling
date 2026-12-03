"""Wall-time of the JAX Certified prototype (backends A and B) and of the library al.PointSolver under JAX.

usage: python time_certified_jax.py [--cases galaxy,viz_cluster,pandora] [--K 128] [--s-stop 0.01] [--force]
       python time_certified_jax.py --configs K128_s0.01_ck_kn32,K128_s0.01_ck_kn32_nb --backends B --skip-library
       (--configs: run_certified_jax config names, overriding --K / --s-stop; nb = without the ball test)

Timings are only meaningful on a quiet machine: before every timing block the 1-minute load average is
read; if it is >= 4 the block is skipped (recorded as "skipped: load L") unless --force (then the
load is stored next to the number and the number must not be quoted as a benchmark).

Per (case, backend): compile time (first call), then 5 warm-ups and the median / p10 / p90 of N >= 20
synchronised calls (jax.block_until_ready), for one source (S = 1) and for all the model's sources
(S = number of sources). Library baseline: al.PointSolver(use_jax=True) at production scale (0.2"
galaxy, 1.0" clusters, precision 0.001", |mu| > 0.1), timed exactly as
scratch/cluster_solver_grid_2026-11-28/grid_lib.time_jax (tracer as a pytree argument).

Writes results/certified_jax/timing.json.
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import argparse
import json
import os
import sys
import time

import numpy as np

import solver_certified_jax as SJ
import jax
import jax.numpy as jnp

import run_certified_jax as R

GRID_LIB = __import__(
    "_paths"
).GRID_LIB  # pandora grid_lib.py ($PSR_GRID_LIB; default results/cluster/image_plane/point_solver/data/pandora)
LIB_SCALE = {"galaxy": 0.2, "cluster": 1.0}
MAX_LOAD = 4.0


def load(wait_s=120):
    """1-minute load; waits up to wait_s for it to drop below MAX_LOAD (our own previous block raises it)."""
    t0 = time.time()
    while os.getloadavg()[0] >= MAX_LOAD and time.time() - t0 < wait_s:
        time.sleep(5)
    return os.getloadavg()[0]


def timed(f, args, n_warm=5, n_calls=20):
    t0 = time.perf_counter()
    jax.block_until_ready(f(*args))
    compile_s = time.perf_counter() - t0
    for _ in range(n_warm):
        jax.block_until_ready(f(*args))
    ts = []
    for _ in range(n_calls):
        t = time.perf_counter()
        jax.block_until_ready(f(*args))
        ts.append(time.perf_counter() - t)
    return {
        "compile_s": compile_s,
        "median_ms": 1e3 * float(np.median(ts)),
        "p10_ms": 1e3 * float(np.percentile(ts, 10)),
        "p90_ms": 1e3 * float(np.percentile(ts, 90)),
        "n_calls": n_calls,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="galaxy,viz_cluster,pandora")
    ap.add_argument("--K", type=int, default=128)
    ap.add_argument("--s-stop", type=float, default=0.01)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--skip-library", action="store_true")
    ap.add_argument("--backends", default="B,A")
    ap.add_argument("--configs", default=None)
    a = ap.parse_args()
    cfgs = (
        [(c, *R.parse_config(c)) for c in a.configs.split(",")]
        if a.configs
        else [(None, a.K, a.s_stop, {})]
    )
    tables = SJ.build_tables()
    rows = []
    for case in a.cases.split(","):
        probs, _ = R.load_set(case)
        grp = R.group_by_model(probs)[0]
        if case == "pandora":
            grp = [p for p in grp if "rand_" not in p.label][:7]
        scale = R.START[grp[0].meta["scale"]]
        for be, (cname, K, s_stop, opts) in [(b, c) for b in a.backends.split(",") for c in cfgs]:
            cj = SJ.CertifiedJax(
                grp[0].field, scale, s_stop=s_stop, K=K, backend=be, tables=tables, **opts
            )
            model, info = cj.model_from_lensmap(grp[0].lensmap)
            for S in sorted({1, len(grp)}):
                L = load()
                row = {
                    "case": case,
                    "backend": be,
                    "K": K,
                    "s_stop": s_stop,
                    "config": cname,
                    "S": S,
                    "load_before": L,
                    "n_profiles": info["n_profiles"],
                }
                if L >= MAX_LOAD and not a.force:
                    row["skipped"] = f"load {L:.1f} >= {MAX_LOAD}"
                else:
                    sub = grp[:S]
                    src = {
                        "beta": jnp.asarray(np.array([p.beta for p in sub])),
                        "ratio": jnp.asarray([R.ratio_of(p.lensmap)[0] for p in sub]),
                    }
                    f = lambda m, s_: cj.solve(m, s_, info)
                    row.update(timed(f, (model, src)))
                    row["per_source_ms"] = row["median_ms"] / S
                    row["load_after"] = os.getloadavg()[0]
                print(json.dumps(row), flush=True)
                rows.append(row)
        if not a.skip_library:
            sys.path.insert(0, GRID_LIB)
            import grid_lib as gl

            p = grp[0]
            L = load()
            sc = LIB_SCALE[p.meta["scale"]]
            row = {
                "case": case,
                "backend": "library PointSolver (JAX)",
                "scale": sc,
                "S": 1,
                "load_before": L,
            }
            if L >= MAX_LOAD and not a.force:
                row["skipped"] = f"load {L:.1f} >= {MAX_LOAD}"
            else:
                r = gl.time_jax(
                    p.lensmap.raw_tracer,
                    p.beta,
                    p.lensmap.source_redshift,
                    sc,
                    p.field["size"],
                    0.001,
                    0.1,
                    origin=tuple(p.field["origin"]),
                    n_warm=5,
                    n_calls=20,
                )
                r.pop("images", None)
                row.update(r)
                row["load_after"] = os.getloadavg()[0]
            print(json.dumps(row), flush=True)
            rows.append(row)
    R.OUT.mkdir(parents=True, exist_ok=True)
    path = R.OUT / "timing.json"
    old = json.loads(path.read_text()) if path.exists() else []
    path.write_text(
        json.dumps(
            old + [{"run": time.strftime("%Y-%m-%d %H:%M"), "rows": rows}], indent=1, default=float
        )
    )
    n_skip = sum("skipped" in r for r in rows)
    R.progress(
        f"timing run: {len(rows) - n_skip} blocks timed, {n_skip} skipped for load (max load seen {max(r['load_before'] for r in rows):.1f})"
    )


if __name__ == "__main__":
    main()
