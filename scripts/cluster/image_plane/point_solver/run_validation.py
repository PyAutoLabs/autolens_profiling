"""Validation of the frozen Fast / Adaptive settings on unseen sets (cases_targeted.py), with baselines.

usage: python run_validation.py <case> [--solvers tri_prod,tri_fine,fast,adapt0,adapt1,cert]

Solvers (all run UNCHANGED; nothing here is tuned):
  tri_prod   library-equivalent triangle (strict keep, nd1, D0) at 1.0" (clusters) / 0.2" (galaxy)
  tri_fine   the same at 0.25" / 0.05"
  fast       run_seed.FINAL["Fast"]["galaxy"] (h 0.8"); defined for galaxy-scale only (not run on clusters)
  adapt0     run_seed.FINAL["Adaptive"] (h 0.8" galaxy, 2.0" clusters), lattice offset (0, 0)
  adapt1     the same at lattice offset (0.31, 0.73)
  cert       solver_certified.CertConfig(scale = run_certified.DEFAULT_SCALES first entry: 0.4" galaxy,
             2.0" clusters), mode full; refusals recorded, never worked around
Scores: score_generic (one-to-one matching at 0.01"), written to results/scores/<case>__V_<solver>.json.
Summary rows: results/validation/<case>.json (lost/roots, spurious, unmatched_real, duplicates, overflow,
evaluations per problem, refusals, roots outside the field, unstable-truth problems).
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import argparse
import json
import time

import numpy as np

import cases_targeted as ct
import score_generic as sg
import solver_proto as sp
import solver_seed as ss
import truth as tr
import run_seed as rs

OUT = ct.cs.RESULTS / "validation"
SOLVERS = ("tri_prod", "tri_fine", "fast", "adapt0", "adapt1", "cert")
TRI_SCALE = {
    "tri_prod": {"cluster": 1.0, "galaxy": 0.2},
    "tri_fine": {"cluster": 0.25, "galaxy": 0.05},
}
CERT_SCALE = {"cluster": 2.0, "galaxy": 0.4}
OFFSETS = {"adapt0": (0.0, 0.0), "adapt1": (0.31, 0.73)}


def frozen_cfg(solver, scale):
    if solver == "fast":
        base = rs.FINAL["Fast"]["galaxy"] if scale == "galaxy" else None
        off = (0.0, 0.0)
    else:
        base = rs.FINAL["Adaptive"]["galaxy" if scale == "galaxy" else "simple"]
        off = OFFSETS[solver]
    if base is None:
        return None
    return ss.SeedConfig(**{**base.to_dict(), "offset": off})


def outside_field(pos, field_):
    half = 0.5 * field_["size"]
    return bool(np.abs(np.asarray(pos, float) - np.asarray(field_["origin"], float)).max() > half)


def make_fn(solver, scale, store):
    if solver.startswith("tri"):
        cfg = sp.SolverConfig(scale=TRI_SCALE[solver][scale])

        def fn(p):
            o = sp.solve(p.lensmap, p.beta, p.field, cfg)
            return {
                "images": o["images"],
                "stats": {
                    "evals": sum(o["counts"].values()),
                    "step0": o["counts"]["step0"],
                    "max_kept": o["max_kept"],
                    "over20": int(o["max_kept"] > 20),
                },
            }

        return fn, cfg.to_dict()
    if solver in ("fast", "adapt0", "adapt1"):
        cfg = frozen_cfg(solver, scale)
        if cfg is None:
            return None, None
        ss.clear_cache()

        def fn(p):
            try:
                o = ss.solve(p.lensmap, p.beta, p.field, cfg)
            except ValueError as e:  # seed sharing across source planes refused
                return {
                    "images": np.zeros((0, 2)),
                    "stats": {"refused": 1},
                    "flags": {"refused": str(e)},
                }
            o["stats"]["refused"] = 0
            return o

        return fn, cfg.to_dict()
    if solver == "cert":
        import solver_certified as SC

        cfg = SC.CertConfig(scale=CERT_SCALE[scale], mode="full")
        lb_cache = {}

        def fn(p):
            key = (id(p.lensmap.raw_tracer), p.lensmap.source_redshift)
            if key not in lb_cache:
                lb_cache.clear()
                lb_cache[key] = SC.B.lens_bounds(p.lensmap)
            o = SC.solve_certified(p.lensmap, p.beta, p.field, cfg, lb=lb_cache[key])
            fl = o["flags"]
            store[p.label] = {
                "refused": bool(o.get("refused")),
                "flags": fl,
                "roots": o.get("roots", []),
                "unresolved": len(o.get("unresolved", [])),
                "cell_status": o.get("cell_status"),
                "peak_kept": o.get("peak_kept"),
                "missing": o.get("missing"),
            }
            ov = fl.get("overflow_at_cap") or {}
            return {
                "images": o["images"],
                "parity_sum": o.get("parity_sum_all_certified"),
                "stats": {
                    "evals": sum(o["counts"].values()),
                    "refused": int(bool(o.get("refused"))),
                    "aborted": int(bool(fl.get("aborted"))),
                    "peak_kept": o.get("peak_kept") or 0,
                    "n_unresolved": len(o.get("unresolved", [])),
                    "over100": int(bool(ov.get("100"))),
                    "over500": int(bool(ov.get("500"))),
                },
                "flags": fl,
            }

        return fn, {"scale": cfg.scale, "mode": cfg.mode, "precision": cfg.precision}
    raise ValueError(solver)


def load_problems(case):
    probs = ct.get_targeted(case)
    truth = tr.load_truth(case)
    # Phase 3: no silent drop. Betas come from the truth file; a different problem set raises.
    # (Before 2026-11-29 13:00 this skipped problems whose regenerated beta differed by > 1e-9", which
    # dropped 24 open_fold_galaxy / 143 open_fold_cluster problems once PyAutoGalaxy changed.)
    probs = tr.freeze_sources(case, probs, truth)
    return probs, truth


def run_case(case, solvers=SOLVERS, log=lambda *x: print(*x, flush=True)):
    probs, truth = load_problems(case)
    if not probs:
        raise SystemExit(f"no truth for {case}")
    scale = probs[0].meta["scale"]
    n_models = len({id(p.lensmap.raw_tracer) for p in probs})
    pmap = {p.label: p for p in probs}
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{case}.json"
    data = json.loads(path.read_text()) if path.exists() else {"case": case, "rows": {}}
    data.update(
        problems=len(probs),
        models=n_models,
        scale=scale,
        unstable_truth=[p.label for p in probs if not truth["problems"][p.truth_key]["stable"]],
    )
    for solver in solvers:
        store = {}
        fn, cfgd = make_fn(solver, scale, store)
        if fn is None:
            data["rows"][solver] = {
                "solver": solver,
                "not_run": "Fast is defined for galaxy-scale lenses only",
            }
            continue
        t0 = time.time()
        name = f"V_{solver}"
        s = sg.score_solver(
            case, probs, fn, name, truth=truth, log=None, write=True, extra={"config": cfgd}
        )
        sc = json.loads((sg.SCORE_DIR / f"{case}__{name}.json").read_text())
        lost_in, lost_out = 0, 0
        for r in sc["problems"]:
            fld = pmap[r["label"]].field
            for l in r["lost"]:
                l["outside_field"] = outside_field(l["position"], fld)
                lost_out += l["outside_field"]
                lost_in += not l["outside_field"]
        roots_out = 0
        for p in probs:
            for q in truth["problems"][p.truth_key]["roots"]:
                if (
                    q["accepted"]
                    and abs(q["magnification"]) > sg.MU_THR
                    and outside_field(q["position"], p.field)
                ):
                    roots_out += 1
        if solver == "cert":
            for r in sc["problems"]:
                r["cert"] = store.get(r["label"])
        (sg.SCORE_DIR / f"{case}__{name}.json").write_text(json.dumps(sc, indent=1, default=float))
        m, mx, tot = s["stats_mean"], s["stats_max"], s["stats_total"]
        if solver in ("fast", "adapt0", "adapt1"):
            cost = rs.diag_cost(s, n_models, len(probs))
            evals = cost["total_jaxeq_per_source_amortised"]
            overflow = {
                "problems_overflowing_K": int(
                    sum(1 for r in sc["problems"] if (r["stats"].get("overflow") or 0) > 0)
                ),
                "max_overflow": mx.get("overflow", 0),
                "K": cfgd["K"],
            }
            extra = {"cost": cost, "cand_max": mx.get("cand_total", 0)}
        elif solver == "cert":
            evals = m.get("evals", 0)
            overflow = {
                "problems_over_100": int(tot.get("over100", 0)),
                "problems_over_500": int(tot.get("over500", 0)),
                "aborted": int(tot.get("aborted", 0)),
                "peak_kept_max": mx.get("peak_kept", 0),
            }
            extra = {"unresolved_total": tot.get("n_unresolved", 0)}
        else:
            evals = m.get("evals", 0)
            overflow = {
                "problems_kept_over_20 (JAX cap)": int(tot.get("over20", 0)),
                "max_kept": mx.get("max_kept", 0),
            }
            extra = {}
        refused = int(tot.get("refused", 0))
        row = {
            "solver": solver,
            "config": cfgd,
            "roots": s["roots"],
            "lost": s["lost"],
            "lost_in_field": lost_in,
            "lost_outside_field": lost_out,
            "roots_outside_field": roots_out,
            "spurious": s["spurious"],
            "unmatched_real": s["unmatched_real"],
            "duplicates": s["duplicates"],
            "near_oracle_other": s["near_oracle_other"],
            "refused": refused,
            "roots_scored": s["roots"]
            - (
                sum(r["roots"] for r in sc["problems"] if (r["stats"] or {}).get("refused"))
                if refused
                else 0
            ),
            "overflow": overflow,
            "evals_per_problem": evals,
            "parity_mismatch": s["parity_mismatch"],
            "parity_checked": s["parity_checked"],
            "problems_with_loss": s["problems_with_loss"],
            "wall_s": time.time() - t0,
            **extra,
        }
        data["rows"][solver] = row
        path.write_text(json.dumps(data, indent=1, default=float))
        msg = (
            f"{case:<20} {solver:<8} lost {s['lost']}/{s['roots']} (outside field {lost_out}) spur {s['spurious']} "
            f"unm_real {s['unmatched_real']} dup {s['duplicates']} refused {refused} evals/prob {evals:.0f} "
            f"({row['wall_s']:.0f}s)"
        )
        log(msg)
        with open(ct.cs.RESULTS / "_progress_validation.md", "a") as fh:
            fh.write(f"- {time.strftime('%H:%M')} validation run: {msg}\n")
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("--solvers", default=",".join(SOLVERS))
    a = ap.parse_args()
    run_case(a.case, a.solvers.split(","))


if __name__ == "__main__":
    main()
