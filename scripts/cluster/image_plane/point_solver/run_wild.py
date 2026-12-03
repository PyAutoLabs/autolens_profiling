"""Wild prior draws (cases_wild.py): JAX Certified flags / overflow / kept cells, and silent losses against the
NumPy Certified solver run uncapped.

usage:
  python run_wild.py jax <set> [--configs K64_s0.01_ck_kn32,...] [--start 0 --stop N]
  python run_wild.py numpy <set> --cfg K256_s0.01_ck_kn32 [--n 150] [--start i --stop j]   NumPy uncapped on a sample
  python run_wild.py compare <set> --cfg K256_s0.01_ck_kn32                                silent losses
  python run_wild.py fallback <set> --cfg K256_s0.01_ck_kn32 [--K 1024]                   re-solve flagged problems
  python run_wild.py report

Sample for NumPy: every problem flagged at ANY K of the JAX runs, plus a seeded random subsample, to at least
--n problems. NumPy Certified: solver_certified.solve_certified (mode full, same start scale, precision
0.001", no cap). A NumPy-certified root with |mu| > 0.1 inside the field that JAX does not return (match
1e-3") in a problem with no JAX flag is a SILENT LOSS.

Outputs: results/certified_jax/wild/<set>__<cfg>.json, <set>__numpy.json (+ shards), <set>__compare__<cfg>.json,
<set>__fallback__<cfg>.json.
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import argparse
import glob
import json
import math
import time

import numpy as np

import solver_certified_jax as SJ
import jax
import jax.numpy as jnp

import bounds as B
import cases as cs
import cases_wild as W
import run_certified_jax as R

OUT = cs.RESULTS / "certified_jax" / "wild"
START = {"galaxy": 0.4, "cluster": 2.0}
MATCH = 1e-3


def problems(name, start=0, stop=None):
    p = W.get_wild(name)
    return p[start:stop]


def jax_run(name, configs, start=0, stop=None):
    probs = problems(name, start, stop)
    scale = START[probs[0].meta["scale"]]
    tables = SJ.build_tables()
    OUT.mkdir(parents=True, exist_ok=True)
    for cfg in configs:
        K, s_stop, opts = R.parse_config(cfg)
        cj = SJ.CertifiedJax(
            probs[0].field, scale, s_stop=s_stop, K=K, backend="B", tables=tables, **opts
        )
        t0 = time.perf_counter()
        res, tc = R.run_solver(cj, probs)
        wall = time.perf_counter() - t0
        rows = {}
        for p in probs:
            o = res[p.label]
            if o["refused"]:
                rows[p.label] = {"refused": True, "info": o["info"]}
                continue
            rows[p.label] = {
                "refused": False,
                "images": np.asarray(o["images"]).tolist(),
                "overflow": o["overflow"],
                "cut_overflow": o.get("cut_overflow"),
                "n_faint": o.get("n_faint"),
                "n_unresolved_raw": o.get("n_unresolved_raw"),
                "beta": p.beta.tolist(),
                "search_overflow": o["search_overflow"],
                "newton_overflow": o["newton_overflow"],
                "n_unresolved": o["n_unresolved"],
                "unresolved_centroids": o["unresolved_centroids"],
                "n_pass_max": o["n_pass_max"],
                "n_pass_levels": o["n_pass_levels"],
                "n_need_newton": o["n_need_newton"],
                "n_roots": o["n_roots"],
                "mu_roots": o["mu_roots"],
            }
        tag = f"{name}__{cfg}" + (f"__{start}_{stop}" if (start or stop) else "")
        (OUT / f"{tag}.json").write_text(
            json.dumps(
                {"set": name, "cfg": cfg, "wall_s": wall, "load": R._load(), "rows": rows},
                default=float,
            )
        )
        acc = [r for r in rows.values() if not r["refused"]]
        pk = np.array([r["n_pass_max"] for r in acc]) if acc else np.zeros(1)
        msg = (
            f"wild {name} {cfg} [{start}:{stop}]: {len(rows)} problems, refused {len(rows) - len(acc)}, overflow "
            f"{sum(r['overflow'] for r in acc)}, unresolved>0 {sum(r['n_unresolved'] > 0 for r in acc)}, peak kept median "
            f"{np.median(pk):.0f} p95 {np.percentile(pk, 95):.0f} max {pk.max()} ({wall:.0f}s, load {R._load():.1f})"
        )
        print(msg, flush=True)
        R.progress(msg)


def load_jax(name, cfg):
    rows = {}
    for f in sorted(glob.glob(str(OUT / f"{name}__{cfg}*.json"))):
        if (
            "__compare" in f
            or "__fallback" in f
            or "__numpy" in f
            or "__flags" in f
            or "__sources" in f
        ):
            continue
        if json.loads(open(f).read()).get("cfg") != cfg:
            continue
        rows.update(json.loads(open(f).read())["rows"])
    return rows


def flagged(r):
    return r["refused"] or r["overflow"] or r["n_unresolved"] > 0


def numpy_sample(name, cfg, n):
    labels = [p.label for p in problems(name)]
    fl = set()
    for f in glob.glob(str(OUT / f"{name}__K*.json")):
        if "__compare" in f or "__fallback" in f:
            continue
        for lab, r in json.loads(open(f).read())["rows"].items():
            if flagged(r):
                fl.add(lab)
    rng = np.random.default_rng(42)
    rest = [l for l in labels if l not in fl]
    extra = rng.choice(len(rest), size=max(0, min(len(rest), n - len(fl))), replace=False)
    return sorted(fl | {rest[i] for i in extra}, key=labels.index), fl


def phase2_labels(name):
    """Labels of the phase-2 NumPy comparison (every problem flagged at any K in phase 2 + the seeded random
    subsample, seed 42), read from the phase-2 NumPy outputs."""
    labs = set()
    for f in glob.glob(str(OUT / f"{name}__numpy__*.json")):
        labs |= set(json.loads(open(f).read()))
    return labs


def numpy3_sample(name, cfg):
    """Phase 3: the phase-2 sample plus every problem the frozen cfg flags (overflow or unresolved)."""
    labels = [p.label for p in problems(name)]
    fl = {lab for lab, r in load_jax(name, cfg).items() if flagged(r)}
    return sorted(phase2_labels(name) | fl, key=labels.index), fl


def numpy_run(name, cfg, n, start, stop, phase3=False):
    import solver_certified as SC

    sample, fl = numpy3_sample(name, cfg) if phase3 else numpy_sample(name, cfg, n)
    sample = sample[start:stop]
    probs = {p.label: p for p in problems(name)}
    scale = START[next(iter(probs.values())).meta["scale"]]
    out = {}
    lb_cache = {}
    t0 = time.time()
    for lab in sample:
        p = probs[lab]
        key = (id(p.lensmap.raw_tracer), p.lensmap.source_redshift)
        if key not in lb_cache:
            lb_cache.clear()
            lb_cache[key] = B.lens_bounds(p.lensmap)
        o = SC.solve_certified(
            p.lensmap, p.beta, p.field, SC.CertConfig(scale=scale, mode="full"), lb=lb_cache[key]
        )
        out[lab] = {
            "refused": bool(o.get("refused")),
            "flags": {k: v for k, v in o["flags"].items() if k != "overflow_at_cap"},
            "roots": o.get("roots", []),
            "n_unresolved": len(o.get("unresolved", [])),
            "peak_kept": o.get("peak_kept"),
            "evals": int(sum(o["counts"].values())),
            "wall_s": o.get("wall_s"),
            "flagged_jax_any_K": lab in fl,
        }
    OUT.mkdir(parents=True, exist_ok=True)
    tagn = "numpy3" if phase3 else "numpy"
    (OUT / f"{name}__{tagn}__{start}_{stop}.json").write_text(json.dumps(out, default=float))
    msg = f"wild {name} NumPy uncapped on sample [{start}:{stop}] of {len(numpy_sample(name, cfg, n)[0])}: {len(out)} solved ({time.time() - t0:.0f}s)"
    print(msg, flush=True)
    R.progress(msg)


def compare(name, cfg, phase3=False):
    npr = {}
    for f in glob.glob(str(OUT / f"{name}__{'numpy3' if phase3 else 'numpy'}__*.json")):
        npr.update(json.loads(open(f).read()))
    jr = load_jax(name, cfg)
    probs = {p.label: p for p in problems(name)}
    rows = []
    for lab, nr in npr.items():
        j = jr.get(lab)
        if j is None:
            continue
        p = probs[lab]
        half = 0.5 * p.field["size"]
        roots = [
            r
            for r in nr["roots"]
            if abs(r["mu"]) > 0.1
            and np.abs(np.asarray(r["position"]) - np.asarray(p.field["origin"])).max() <= half
        ]
        imgs = np.asarray(j.get("images", []), float).reshape(-1, 2)
        lost = []
        for r in roots:
            d = np.hypot(*(imgs - np.asarray(r["position"])).T).min() if len(imgs) else np.inf
            if d > MATCH:
                lost.append({"position": r["position"], "mu": r["mu"], "dist": float(d)})
        extra = []
        npos = np.asarray([r["position"] for r in nr["roots"]], float).reshape(-1, 2)
        for im in imgs:
            d = np.hypot(*(npos - im).T).min() if len(npos) else np.inf
            if d > MATCH:
                extra.append({"position": im.tolist(), "dist": float(d)})
        fl = flagged(j)
        rows.append(
            {
                "label": lab,
                "numpy_refused": nr["refused"],
                "jax_refused": j["refused"],
                "numpy_roots": len(roots),
                "lost": lost,
                "extra_jax": extra,
                "jax_flagged": fl,
                "silent": (len(lost) if not fl else 0),
                "numpy_unresolved": nr["n_unresolved"],
                "numpy_aborted": nr["flags"].get("aborted"),
                "jax_overflow": j.get("overflow"),
                "jax_unresolved": j.get("n_unresolved"),
            }
        )
    s = {
        "set": name,
        "cfg": cfg,
        "problems": len(rows),
        "numpy_roots": sum(r["numpy_roots"] for r in rows),
        "lost": sum(len(r["lost"]) for r in rows),
        "silent": sum(r["silent"] for r in rows),
        "lost_in_flagged": sum(len(r["lost"]) for r in rows if r["jax_flagged"]),
        "extra_jax": sum(len(r["extra_jax"]) for r in rows),
        "jax_flagged": sum(r["jax_flagged"] for r in rows),
        "numpy_unresolved_problems": sum(r["numpy_unresolved"] > 0 for r in rows),
    }
    s["n_faint_problems"] = sum((jr[r["label"]].get("n_faint") or 0) > 0 for r in rows)
    (OUT / f"{name}__compare{'3' if phase3 else ''}__{cfg}.json").write_text(
        json.dumps({"summary": s, "rows": rows}, indent=1, default=float)
    )
    msg = (
        f"wild {name} compare {cfg}: {s['problems']} problems, NumPy roots {s['numpy_roots']}, JAX lost {s['lost']} "
        f"(SILENT {s['silent']}, in flagged {s['lost_in_flagged']}), JAX extra {s['extra_jax']}, NumPy unresolved>0 {s['numpy_unresolved_problems']}"
    )
    print(msg, flush=True)
    R.progress(msg)


def fallback(name, cfg, K, levels=0):
    """Re-solve every flagged (overflow or n_unresolved > 0) problem of the cfg run at K slots (K=None: the cfg's K)
    and s_stop / 2**levels (levels extra refinement levels), Newton on max(kn, 64) slots."""
    jr = load_jax(name, cfg)
    fl = [lab for lab, r in jr.items() if not r["refused"] and flagged(r)]
    probs = {p.label: p for p in problems(name)}
    sub = [probs[l] for l in fl]
    k0, s_stop0, opts = R.parse_config(cfg)
    K = K or k0
    s_stop = s_stop0 / 2**levels
    out = {
        "set": name,
        "cfg": cfg,
        "K": K,
        "levels": levels,
        "s_stop": s_stop,
        "flagged": len(fl),
        "rows": {},
    }
    if sub:
        opts["K_newton"] = max(opts.get("K_newton") or 0, 64)
        cj = SJ.CertifiedJax(
            sub[0].field, START[sub[0].meta["scale"]], s_stop=s_stop, K=K, backend="B", **opts
        )
        res, _ = R.run_solver(cj, sub)
        for p in sub:
            o = res[p.label]
            r0 = jr[p.label]
            out["rows"][p.label] = {
                "before": {
                    "overflow": r0["overflow"],
                    "n_unresolved": r0["n_unresolved"],
                    "n_pass_max": r0["n_pass_max"],
                },
                "after": {
                    "overflow": o["overflow"],
                    "n_unresolved": o["n_unresolved"],
                    "n_pass_max": o["n_pass_max"],
                    "n_faint": o.get("n_faint"),
                    "cut_overflow": o.get("cut_overflow"),
                    "unresolved_centroids": o["unresolved_centroids"],
                    "images": np.asarray(o["images"]).tolist(),
                    "mu_roots": o["mu_roots"],
                },
                "meta": {
                    k: v
                    for k, v in p.meta.items()
                    if k in ("near_ring", "theta_e", "ell_comps", "shear", "source_kind", "family")
                },
                "beta": p.beta.tolist(),
            }
    clear = sum(
        1
        for r in out["rows"].values()
        if not (r["after"]["overflow"] or r["after"]["n_unresolved"] > 0)
    )
    out["cleared"] = clear
    tag = f"K{K}" + (f"_lev{levels}" if levels else "")
    (OUT / f"{name}__fallback__{cfg}__{tag}.json").write_text(
        json.dumps(out, indent=1, default=float)
    )
    msg = f"wild {name} fallback from {cfg} at K={K}, s_stop={s_stop:g} (+{levels} levels): {clear}/{len(fl)} flagged problems clear"
    print(msg, flush=True)
    R.progress(msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what")
    ap.add_argument("set", nargs="?")
    ap.add_argument(
        "--configs",
        default="K64_s0.01_ck_kn32,K128_s0.01_ck_kn32,K256_s0.01_ck_kn32,K512_s0.01_ck_kn32",
    )
    ap.add_argument("--cfg", default="K256_s0.01_ck_kn32")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--K", type=int, default=None, help="fallback K (default: the cfg's K)")
    ap.add_argument(
        "--levels",
        type=int,
        default=0,
        help="fallback: extra refinement levels (s_stop / 2**levels)",
    )
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=None)
    ap.add_argument(
        "--phase3",
        action="store_true",
        help="numpy/compare: phase-2 sample + problems flagged by --cfg",
    )
    a = ap.parse_args()
    if a.what == "jax":
        jax_run(a.set, a.configs.split(","), a.start, a.stop)
    elif a.what == "numpy":
        numpy_run(a.set, a.cfg, a.n, a.start, a.stop, phase3=a.phase3)
    elif a.what == "compare":
        compare(a.set, a.cfg, phase3=a.phase3)
    elif a.what == "fallback":
        fallback(a.set, a.cfg, a.K, a.levels)
    else:
        raise SystemExit(a.what)


if __name__ == "__main__":
    main()
