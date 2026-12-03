"""Experiment driver for the seed/polish/account family (solver_seed.py).

usage: python run_seed.py <stage> <case> [--n N]

Stages (configs in STAGES below) are scanned on every problem of the case whose truth is cached
(problem counts = results/truth). Each config's summary and lost-root list is appended to
results/seed_runs/<stage>__<case>.jsonl (one line per config). ``final`` stages also write the
full per-problem score JSON to results/scores/<case>__S_<label>.json and a per-lost-root
diagnosis.
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import argparse
import itertools
import json
import time

import numpy as np

import cases as cs
import score_generic as sg
import solver_seed as ss
import truth as tr

OUT = cs.RESULTS / "seed_runs"
COUNTS = {"galaxy": 60, "galaxy_subhalo": 60, "simple": 20, "viz_cluster": 10, "pandora": 2}
H = {
    "galaxy": (0.4, 0.2, 0.1),
    "galaxy_subhalo": (0.4, 0.2, 0.1),
    "simple": (2.0, 1.0, 0.5),
    "viz_cluster": (2.0, 1.0, 0.5),
    "pandora": (2.0, 1.0, 0.5),
}
RINGS = {
    "off": {},
    "R4x8": dict(rings=True, ring_n_r=4, ring_n_theta=8),
    "R6x12": dict(rings=True, ring_n_r=6, ring_n_theta=12),
    "R8x16": dict(rings=True, ring_n_r=8, ring_n_theta=16),
}
HB = {
    "galaxy": (0.8, 0.4, 0.2),
    "galaxy_subhalo": (0.8, 0.4, 0.2),
    "simple": (4.0, 2.0, 1.0),
    "viz_cluster": (4.0, 2.0, 1.0),
    "pandora": (4.0, 2.0, 1.0),
}
RINGS["B3x8"] = dict(
    rings=True,
    ring_bridge=True,
    ring_n_r=3,
    ring_n_theta=8,
    ring_fmin=0.25,
    ring_fmax=2.0,
    ring_rmax_h=1.5,
)
RINGS["B5x12"] = dict(
    rings=True,
    ring_bridge=True,
    ring_n_r=5,
    ring_n_theta=12,
    ring_fmin=0.1,
    ring_fmax=2.0,
    ring_rmax_h=1.5,
)
RINGS["B3x6"] = dict(
    rings=True,
    ring_bridge=True,
    ring_n_r=3,
    ring_n_theta=6,
    ring_fmin=0.25,
    ring_fmax=2.0,
    ring_rmax_h=1.5,
)
TABLE_KEYS = ["seed_points", "cand", "overflow", "newton_pt_iters"]


def stage_configs(stage, case):
    hs = H[case]
    if stage == "A":  # what removes all misses: generous K and iterations
        for h, rule, rk, crit in itertools.product(
            hs, ("i", "ii", "iii"), ("off", "R4x8", "R8x16"), (False, True)
        ):
            yield ss.SeedConfig(h=h, rule=rule, crit=crit, K=500, n_iter=40, **RINGS[rk])
    elif stage == "A2":  # pruned stage A (no critical seeds, one ring density) for expensive cases
        for h, rule, rk in itertools.product(hs, ("i", "ii", "iii"), ("off", "R4x8")):
            yield ss.SeedConfig(h=h, rule=rule, K=500, n_iter=40, **RINGS[rk])
    elif (
        stage == "B"
    ):  # cost: coarser lattices, bridged rings, lattice-difference Jacobian, fewer iterations
        hb = HB[case]
        rules = (("i", {}), ("ii", {}), ("ii", {"lattice_jac": "lattice"}), ("iii", {}))
        its = (10,) if case == "pandora" else (10, 20)
        if case == "pandora":
            rules = rules[:2]
        for h, (rule, rkw), rk, it in itertools.product(hb, rules, ("off", "B3x8", "B5x12"), its):
            yield ss.SeedConfig(h=h, rule=rule, K=100, n_iter=it, **rkw, **RINGS[rk])
    elif stage == "C":  # cut cost of the candidates: K, iterations, c, ring density
        galaxy = case.startswith("galaxy")
        if galaxy:  # Fast candidates: lattice only
            for h, rule, c, it in itertools.product(
                (0.8, 1.2, 1.75), ("ii", "iii"), (0.5, 1.0, 2.0), (5, 8, 10)
            ):
                if rule == "iii" and c != 1.0:
                    continue
                yield ss.SeedConfig(h=h, rule=rule, c=c, K=20, n_iter=it)
        hs = (0.8, 1.2) if galaxy else (2.0, 4.0)
        for h, rk, c, it, K in itertools.product(
            hs, ("B3x8", "B5x12", "B3x6"), (1.0, 2.0), (5, 8, 10), (20, 100)
        ):
            yield ss.SeedConfig(h=h, rule="i", c=c, K=K, n_iter=it, **RINGS[rk])
    else:
        raise SystemExit(f"unknown stage {stage}")


def diag_cost(s, n_models, n_problems):
    m = s["stats_mean"]
    seed_model = s["stats_max"].get("seed_jaxeq", 0)
    newton = m.get("newton_jaxeq", 0)
    # seed tables are shared by the sources of one model (independent of the in-process cache)
    amort = m.get("seed_jaxeq", 0) * n_models / max(n_problems, 1)
    return {
        "seed_jaxeq_per_model": seed_model,
        "newton_jaxeq_per_source": newton,
        "total_jaxeq_per_source_amortised": amort + newton,
        "total_jaxeq_per_source_unshared": seed_model + newton,
        "models": n_models,
    }


def run_config(case, probs, truth, cfg, write=False, log=lambda *x: print(*x, flush=True)):
    name = "S_" + cfg.label()
    cfg.name = name
    t0 = time.time()
    s = sg.score_solver(
        case,
        probs,
        ss.solve_fn(cfg),
        name,
        truth=truth,
        log=None,
        write=write,
        extra={"config": cfg.to_dict()},
        table_keys=TABLE_KEYS,
    )
    n_models = len({id(p.lensmap.raw_tracer) for p in probs})
    s["cost"] = diag_cost(s, n_models, len(probs))
    s["config"] = cfg.to_dict()
    s["name"] = name
    s["run_s"] = time.time() - t0
    c = s["cost"]
    log(
        f"{s['table_line'].split('|')[0]}| seeds/model {c['seed_jaxeq_per_model']:.0f} newton/src "
        f"{c['newton_jaxeq_per_source']:.0f} tot/src(amort) {c['total_jaxeq_per_source_amortised']:.0f} "
        f"maxover {s['stats_max'].get('overflow', 0):.0f} ({s['run_s']:.0f}s)"
    )
    return s


def lost_detail(case, probs, truth, cfg):
    """Re-run one config and return per-problem rows (lost roots with positions)."""
    name = "S_" + cfg.label()
    rows = []
    for p in probs:
        rows.append((p, sg.score_problem(p, ss.solve_fn(cfg), truth["problems"][p.truth_key])))
    return rows


# ----------------------------------------------------------------------------- diagnosis
def diagnose(problem, cfg, root, tol=1e-5):
    """Why was this oracle root not returned? Checks, in order: outside the field; whether any
    polished candidate reached it (then acceptance / dedup / mu cut); whether a candidate beyond
    the cap K would have reached it (capped); whether more Newton iterations would (iterations);
    whether any table seed within 3 local spacings converges to it when forced through Newton
    (selection rule excluded it) or none does (no seed in its basin: seed spacing)."""
    lm, beta_s, fld = problem.lensmap, np.asarray(problem.beta, float), problem.field
    pos = np.asarray(root["position"], float)
    saved = dict(lm.counts)
    out = {
        "position": root["position"],
        "mu": root["mu"],
        "dist_centre": root["dist_nearest_centre"],
        "dist_other_root": root["dist_nearest_other_root"],
    }
    half = 0.5 * fld["size"]
    if np.abs(pos - np.asarray(fld["origin"])).max() > half:
        out["why"] = "outside field"
    table, _ = ss.get_table(lm, fld, cfg)
    big = ss.SeedConfig(**{**cfg.to_dict(), "K": 10**9, "offset": tuple(cfg.offset)})
    x, sp, b, A, kind, n_all, _ = ss.select(table, lm, beta_s, big)

    def reach(x0, sp0, b0, A0, n_iter):
        c = ss.SeedConfig(**{**cfg.to_dict(), "n_iter": n_iter, "offset": tuple(cfg.offset)})
        xs, r, rn, Af, _ = ss.newton(lm, x0, sp0, b0, A0, beta_s, c, fld)
        d = np.hypot(*(xs - pos).T)
        return d, rn

    if len(x):
        d, rn = reach(x, sp, b, A, cfg.n_iter)
        hit = np.nonzero(d < tol)[0]
        if len(hit):
            i = hit[0]
            if i >= cfg.K:
                out.setdefault(
                    "why", f"capped (first reaching candidate ranked {i + 1} > K={cfg.K})"
                )
            else:
                out.setdefault(
                    "why",
                    f"reached by candidate {i + 1} but not accepted (|r|={rn[i]:.1e}, d={d[i]:.1e})",
                )
        else:
            d2, _ = reach(x, sp, b, A, 200)
            if (d2 < tol).any():
                out.setdefault("why", f"iterations (reached only with 200 iterations)")
    # all table seeds near the root, forced through Newton
    bl, Al, be, Ae = table.at(lm)
    pts = np.concatenate([table.lat, table.extra])
    spc = np.concatenate([np.full(table.n_lat, cfg.h), table.extra_sp])
    kinds = np.concatenate([np.zeros(table.n_lat, int), table.extra_kind])
    bb = np.concatenate([bl, be])
    AA = np.concatenate(
        [
            Al if Al is not None else np.full((table.n_lat, 2, 2), np.nan),
            Ae if len(table.extra) else np.zeros((0, 2, 2)),
        ]
    )
    dn = np.hypot(*(pts - pos).T)
    near = np.nonzero(dn < 3 * spc)[0]
    out["nearest_seed"] = {
        "dist": float(dn.min()),
        "kind": int(kinds[dn.argmin()]),
        "spacing": float(spc[dn.argmin()]),
    }
    if len(near):
        d, _ = reach(pts[near], spc[near], bb[near], AA[near], cfg.n_iter)
        ok = near[d < tol]
        out["near_seeds"] = int(len(near))
        out["near_seeds_reaching"] = int(len(ok))
        if len(ok):
            r = bb[ok] - beta_s
            if np.isfinite(AA[ok]).all():
                dd, _ = ss._solve2(AA[ok], -r)
                rat = np.hypot(*dd.T) / spc[ok]
                out["reaching_seed_d_over_s_min"] = float(rat.min())
            out.setdefault(
                "why", f"selection rule excluded the {len(ok)} nearby seed(s) that converge to it"
            )
        else:
            out.setdefault(
                "why",
                "seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing)",
            )
    else:
        out.setdefault("why", "seed spacing: no seed within 3 spacings")
    lm.counts = saved
    return out


# ----------------------------------------------------------------------------- final settings
_FAST = dict(rule="ii", c=1.0, K=20, n_iter=10)  # lattice seeds + Newton only
_ADAPT = dict(
    rule="i", c=1.0, K=100, n_iter=10, **RINGS["B3x8"]
)  # + bridged rings around every profile
FINAL: dict = {
    "Fast": {
        "galaxy": ss.SeedConfig(h=0.8, **_FAST),
        "galaxy_subhalo": ss.SeedConfig(h=0.8, **_FAST),
    },
    "Adaptive": {
        "galaxy": ss.SeedConfig(h=0.8, **_ADAPT),
        "galaxy_subhalo": ss.SeedConfig(h=0.8, **_ADAPT),
        "simple": ss.SeedConfig(h=2.0, **_ADAPT),
        "viz_cluster": ss.SeedConfig(h=2.0, **_ADAPT),
        "pandora": ss.SeedConfig(h=2.0, **_ADAPT),
    },
}
OFFSETS = ((0.0, 0.0), (0.5, 0.5), (0.31, 0.73))


def run_final(case, probs, truth, names=None, offsets=OFFSETS):
    """Proposed settings at three lattice offsets: full score JSON + diagnosis of every lost root."""
    rows = []
    for name, per_case in FINAL.items():
        if names and name not in names:
            continue
        base = per_case.get(case)
        if base is None:
            continue
        for off in offsets:
            ss.clear_cache()
            cfg = ss.SeedConfig(**{**base.to_dict(), "offset": off})
            s = run_config(case, probs, truth, cfg, write=True)
            sc = json.loads((sg.SCORE_DIR / f"{case}__{s['name']}.json").read_text())
            diags = []
            for pr, rec in zip(probs, sc["problems"]):
                for l in rec["lost"]:
                    d = diagnose(pr, cfg, l)
                    d["label"] = pr.label
                    diags.append(d)
            rows.append(
                {
                    "setting": name,
                    "offset": list(off),
                    "name": s["name"],
                    **{
                        k: s[k]
                        for k in (
                            "problems",
                            "roots",
                            "lost",
                            "spurious",
                            "unmatched_real",
                            "duplicates",
                            "near_oracle_other",
                            "parity_mismatch",
                            "parity_checked",
                            "stats_mean",
                            "stats_max",
                            "cost",
                            "wall_s",
                        )
                    },
                    "unmatched_real_list": [
                        dict(u, label=r["label"])
                        for r in sc["problems"]
                        for u in r["unmatched_real_list"]
                    ],
                    "diagnoses": diags,
                }
            )
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("case")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--h", type=float, default=None, help="only configs with this lattice spacing")
    ap.add_argument("--offset-index", type=int, default=None, help="final: only this offset")
    a = ap.parse_args()
    n = COUNTS[a.case] if a.n is None else a.n
    probs = cs.get_problems(a.case, n=n)
    truth = tr.load_truth(a.case)
    probs = [p for p in probs if p.truth_key in truth["problems"]]
    bad = [
        p.label
        for p in probs
        if np.abs(np.asarray(truth["problems"][p.truth_key]["beta"]) - p.beta).max() > 1e-9
    ]
    if bad:
        print(
            f"WARNING: {len(bad)} problems have a beta different from their truth record; skipped: {bad[:3]}"
        )
        probs = [p for p in probs if p.label not in bad]
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage == "final":
        offs = OFFSETS if a.offset_index is None else (OFFSETS[a.offset_index],)
        rows = run_final(a.case, probs, truth, offsets=offs)
        tag = "" if a.offset_index is None else f"__o{a.offset_index}"
        (OUT / f"final__{a.case}{tag}.json").write_text(json.dumps(rows, indent=1, default=float))
        for r in rows:
            print(
                r["setting"],
                r["offset"],
                f"lost {r['lost']}/{r['roots']}",
                [d["why"] for d in r["diagnoses"]],
            )
        return
    path = OUT / (
        f"{a.stage}__{a.case}.jsonl" if a.h is None else f"{a.stage}__{a.case}__h{a.h:g}.jsonl"
    )
    print(f"{a.case}: {len(probs)} problems, stage {a.stage}", flush=True)
    t0 = time.time()
    last_h = None
    with open(path, "w") as f:
        for cfg in stage_configs(a.stage, a.case):
            if a.h is not None and abs(cfg.h - a.h) > 1e-12:
                continue
            if cfg.h != last_h:
                ss.clear_cache()
                last_h = cfg.h
            s = run_config(a.case, probs, truth, cfg)
            keep = {
                k: s[k]
                for k in (
                    "name",
                    "config",
                    "problems",
                    "roots",
                    "found",
                    "lost",
                    "spurious",
                    "unmatched_real",
                    "duplicates",
                    "near_oracle_other",
                    "parity_mismatch",
                    "parity_checked",
                    "stats_mean",
                    "stats_max",
                    "cost",
                    "problems_with_loss",
                    "wall_s",
                    "run_s",
                )
            }
            f.write(json.dumps(keep) + "\n")
            f.flush()
    print(f"done {a.stage} {a.case} in {time.time() - t0:.0f}s -> {path}")


if __name__ == "__main__":
    main()
