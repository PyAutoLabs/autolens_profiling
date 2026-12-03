"""Phase 7 (2026-11-30) part D: one quiet timing block (the harness of time_phase6.py / time_phase4.py).

Cases: galaxy, viz_cluster, pandora, ell_cluster_unseen (m00, z 1 sources), smacs (ell_wild_smacs m33), a2744
(real_a2744_ell m00, 2 sources). Solvers: certified JAX with each --cfgs entry (label=config pairs), the library triangle
PointSolver (JAX) at production and fine scale. One source and all of the model's sources; 5 warm-ups + median of 20
synchronised calls, fp64 CPU; compile = first call. Load rule: before each item the 1-minute load is polled until < 2 (shared
budget --max-wait s; afterwards items run at whatever load there is); load before / after recorded per item.

--resolve CASE: also time the automatic "re-solve if flagged" on that case (first --cfgs entry = primary, --fallback =
re-solve configuration): (a) primary alone, (b) fallback alone, (c) a real branch: lax.cond on "any source flagged" at the
top level of one model's solve (only the taken branch runs), (d) vmap over 8 models of one structure of the primary alone,
(e) the same vmap with the conditional inside (under vmap lax.cond becomes a select: both solves run).

Writes results/phase7/timing_phase7.json and appends to results/_progress_phase7.md.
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
import jax
import jax.numpy as jnp

import solver_certified_jax as SJ
import run_certified_jax as R
import time_certified_jax as T
import time_phase6 as T6

LIB_SCALE = T6.LIB_SCALE
STATE = T6.STATE


_T6_PROBLEMS_OF = (
    T6.problems_of
)  # 2026-12-02 fix: kept before _lib_worker patches T6.problems_of (was infinite recursion)


def problems_of(case):
    if case == "a2744":
        import cases_phase7 as C7

        return [p for p in C7.load("real_a2744_ell") if p.label.startswith("real_a2744_ell/m00/")]
    return _T6_PROBLEMS_OF(case)


def _lib_worker(case, scale, S, q):
    T6.problems_of = problems_of  # the child imports time_phase6; route the new case
    T6._lib_worker(case, scale, S, q)


def make_cj(cfg, field_, scale, tables):
    import run_phase7 as R7

    cj = R7.make_cj(cfg, field_, scale)
    return cj


def resolve_block(case, cfg, fb, tables, max_wait, n_models=8):
    """Costs of an automatic re-solve of flagged problems (see module docstring)."""
    import cases_phase7 as C7

    rows = []
    if case == "a2744":
        probs = C7.load("real_a2744_ell")
    else:
        raise ValueError(case)
    allg = R.group_by_model(probs)
    groups = allg[:n_models]
    # 2026-12-02: also a model the primary FLAGS (from the stored validation of the primary), so the real branch is seen taken
    import run_phase7 as R7

    fgrp = None
    vf = R7.OUT / f"val_real_a2744_ell__{cfg}.json"
    if vf.exists():
        rows_ = json.loads(vf.read_text())["rows"]
        fl_ = [g for g in allg if any(R7.R6.flagged(rows_[p.label]) for p in g if p.label in rows_)]
        fgrp = fl_[0] if fl_ else None
    scale = 2.0
    cjp = make_cj(cfg, probs[0].field, scale, tables)
    cjf = make_cj(fb, probs[0].field, scale, tables)
    models, infos = zip(*[cjp.model_from_lensmap(g[0].lensmap) for g in groups])
    info = infos[0]
    ref = cjp.ref_of(info)
    grp = groups[0]
    src = {
        "beta": jnp.asarray(np.array([p.beta for p in grp])),
        "ratio": jnp.asarray([R.ratio_of(p.lensmap)[0] for p in grp]),
    }
    S = len(grp)

    def flag(out):
        return jnp.any(out["overflow"] | (out["n_unresolved"] > 0) | out["refused"])

    def prim(m):
        return cjp._solve_impl(m, src, ref)

    def fall(m):
        return cjf._solve_impl(m, src, ref)

    def common(o, n=64):  # the outputs both branches share (images and flags), n slots
        im, iv = o["images"], o["image_valid"]
        if im.shape[1] < n:
            im = jnp.pad(im, ((0, 0), (0, n - im.shape[1]), (0, 0)), constant_values=jnp.nan)
            iv = jnp.pad(iv, ((0, 0), (0, n - iv.shape[1])), constant_values=False)
        return {
            "images": im[:, :n],
            "image_valid": iv[:, :n],
            "overflow": o["overflow"],
            "n_unresolved": o["n_unresolved"],
            "refused": o["refused"],
        }

    def branch(m):
        o = common(prim(m))
        return jax.lax.cond(flag(o), lambda: common(fall(m)), lambda: o)

    stacked = jax.tree_util.tree_map(lambda *a: jnp.stack(a), *models)
    extra = []
    if fgrp is not None:
        mf, _ = cjp.model_from_lensmap(fgrp[0].lensmap)
        srcf = {
            "beta": jnp.asarray(np.array([p.beta for p in fgrp])),
            "ratio": jnp.asarray([R.ratio_of(p.lensmap)[0] for p in fgrp]),
        }

        def branch_f(m):
            o = common(cjp._solve_impl(m, srcf, ref))
            return jax.lax.cond(flag(o), lambda: common(cjf._solve_impl(m, srcf, ref)), lambda: o)

        extra = [
            (
                f"primary alone, FLAGGED model ({fgrp[0].label.rsplit('/', 1)[0]})",
                jax.jit(lambda m: common(cjp._solve_impl(m, srcf, ref))),
                (mf,),
                len(fgrp),
            ),
            (
                f"primary + lax.cond re-solve (real branch), FLAGGED model ({fgrp[0].label.rsplit('/', 1)[0]})",
                jax.jit(branch_f),
                (mf,),
                len(fgrp),
            ),
        ]
    items = [
        ("primary, one model", jax.jit(lambda m: common(prim(m))), (models[0],), S),
        ("fallback, one model", jax.jit(lambda m: common(fall(m))), (models[0],), S),
        ("primary + lax.cond re-solve (real branch), one model", jax.jit(branch), (models[0],), S),
        (
            f"primary, vmap over {len(models)} models",
            jax.jit(jax.vmap(lambda m: common(prim(m)))),
            (stacked,),
            S * len(models),
        ),
        (
            f"primary + lax.cond re-solve under vmap over {len(models)} models (select: both run)",
            jax.jit(jax.vmap(branch)),
            (stacked,),
            S * len(models),
        ),
    ] + extra
    for label, f, args, n_src in items:
        Lb = T6.wait_quiet(max_wait)
        row = {
            "case": case,
            "item": label,
            "primary": cfg,
            "fallback": fb,
            "load_before": Lb,
            "n_sources": n_src,
        }
        try:
            row.update(
                T.timed(f, args, n_warm=2, n_calls=7)
            )  # 2026-12-02: fewer calls (vmap items take seconds)
            out = f(*args)
            row["flagged_any"] = bool(
                np.any(np.asarray(out["overflow"]) | (np.asarray(out["n_unresolved"]) > 0))
            )
            row["per_source_ms"] = row["median_ms"] / n_src
        except Exception as e:
            row["error"] = f"{type(e).__name__}: {e}"[:400]
        row["load_after"] = os.getloadavg()[0]
        print(json.dumps(row), flush=True)
        rows.append(row)
    jax.clear_caches()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfgs", required=True, help="label=config,label=config,...")
    ap.add_argument("--cases", default="galaxy,viz_cluster,pandora,ell_cluster_unseen,smacs,a2744")
    ap.add_argument("--max-wait", type=float, default=1800)
    ap.add_argument("--lib-compile-limit", type=float, default=600)
    ap.add_argument("--skip-library", action="store_true")
    ap.add_argument("--resolve", default=None)
    ap.add_argument("--fallback", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--skip-certified", action="store_true", help="2026-12-02: library items only")
    a = ap.parse_args()
    commit = (
        os.environ.get("PSR_GALAXY_COMMIT")
        or subprocess.run(
            ["git", "-C", __import__("_paths").GALAXY_REPO, "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
        ).stdout.strip()
    )
    tables = SJ.build_tables()
    cfgs = [c.split("=", 1) for c in a.cfgs.split(",")]
    rows = []
    t_block = time.strftime("%H:%M")
    for case in [c for c in a.cases.split(",") if c]:
        grp = problems_of(case)
        scale = R.START[grp[0].meta["scale"]]
        R._RATIO.clear()
        for label, cname in [] if a.skip_certified else cfgs:
            cj = make_cj(cname, grp[0].field, scale, tables)
            model, info = cj.model_from_lensmap(grp[0].lensmap)
            for S in sorted({1, len(grp)}):
                Lb = T6.wait_quiet(a.max_wait)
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
                row["per_source_ms"] = row["median_ms"] / S
                row["load_after"] = os.getloadavg()[0]
                print(json.dumps(row), flush=True)
                rows.append(row)
            jax.clear_caches()
        if a.skip_library:
            continue
        kind = grp[0].meta["scale"]
        for sname, sc in LIB_SCALE[kind].items():
            for S in sorted({1, len(grp)}):
                Lb = T6.wait_quiet(a.max_wait)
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
                while pr.is_alive() and time.time() - t0 < a.lib_compile_limit + 300:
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
    if a.resolve:
        rows += resolve_block(a.resolve, cfgs[0][1], a.fallback, tables, a.max_wait)
    import run_phase7 as R7

    out_path = R7.OUT / "timing_phase7.json" if a.out is None else __import__("pathlib").Path(a.out)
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
        R7.progress(
            f"timing_phase7 block {t_block}-{time.strftime('%H:%M')}: {len(rows)} items, load before {min(lb):.1f}-{max(lb):.1f}, "
            f"after {min(la):.1f}-{max(la):.1f}, waited {STATE['waited']:.0f} s for load < 2"
        )


if __name__ == "__main__":
    main()
