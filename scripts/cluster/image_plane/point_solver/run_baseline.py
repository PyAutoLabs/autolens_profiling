"""Baseline sweep: library-equivalent strict rule at several start scales, and the fraction rule,
each with finishing D0 / D1 and retain 0 / 2, on every case. Plus the sanity gates.

usage: python run_baseline.py [--cases galaxy,galaxy_subhalo,simple,viz_cluster,pandora]
                              [--gates-only] [--no-gates] [--pandora-scales 1.0,0.5,0.25,0.1]
       python run_baseline.py --no-gates --cases pandora --shard 3/7   (one of 7 parallel shards)
       python run_baseline.py --merge pandora                          (after all shards)
       python run_baseline.py --collect

Problems are the outer loop and configs the inner loop, so each problem's step-0 lattice
deflections are cached once and reused by every config at that scale (counters still count
them per solve). Writes results/scores/<case>__<config>.json, results/baseline_summary.json and
baseline_table.txt (rebuilt from all score files; ``--collect`` does only that),
results/sanity_gates.json, and appends milestones to results/_progress_harness.md.
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import argparse
import json
import time

import numpy as np

import cases as cs
import solver_proto as sp
import score as sc
import truth as tr

GALAXY_SCALES = (0.2, 0.1, 0.05)
CLUSTER_SCALES = (1.0, 0.5, 0.25, 0.1)
FRACTIONS = (0.1, 0.2, 0.4)
PROGRESS = cs.RESULTS / "_progress_harness.md"


def progress(msg):
    line = f"- {time.strftime('%H:%M')} {msg}"
    print(line, flush=True)
    with open(PROGRESS, "a") as f:
        f.write(line + "\n")


def configs_for(case, cluster_scales=CLUSTER_SCALES):
    galaxy = case.startswith("galaxy")
    scales = GALAXY_SCALES if galaxy else cluster_scales
    frac_scale = 0.2 if galaxy else 1.0
    base = [dict(keep="strict", scale=s) for s in scales]
    base += [dict(keep="fraction", f=f, scale=frac_scale) for f in FRACTIONS]
    out = []
    for b in base:
        for fin in ("D0", "D1"):
            for retain in (0, 2):
                cfg = sp.SolverConfig(finishing=fin, retain=retain, **b)
                cfg.name = sc.config_name(cfg)
                out.append(cfg)
    return out


# ----------------------------------------------------------------------------- sanity gates
GATE_ROOT = np.array([10.3599, 8.1492])


def sanity_gates():
    """The 2026-11-28 diagnostic numbers. Their 'simple' tracer is the autolens_visualization
    cluster model = our viz_cluster truth (autolens_profiling's 'simple' is a different model)."""
    gates = {}
    gates["exact_reproduction"] = bool(sp._test())
    p = [q for q in cs.get_problems("viz_cluster", n=0) if q.meta["source"] == "point_0"][0]
    truth = tr.load_truth("viz_cluster")["problems"].get(p.truth_key)
    if truth is None:
        tr.compute("viz_cluster", [p])
        truth = tr.load_truth("viz_cluster")["problems"][p.truth_key]
    roots = [r for r in truth["roots"] if r["accepted"]]
    d = [np.hypot(*(np.asarray(r["position"]) - GATE_ROOT)) for r in roots]
    k = int(np.argmin(d))
    root = roots[k]
    gates["setup"] = {
        "problem": p.label,
        "beta": p.beta.tolist(),
        "field": p.field,
        "redshift": p.lensmap.source_redshift,
    }
    gates["oracle_root_present"] = {
        "pass": bool(d[k] < 1e-3 and abs(root["magnification"] + 0.888) < 0.01),
        "position": root["position"],
        "mu": root["magnification"],
        "distance": float(d[k]),
    }

    def run(cfg):
        cfg.name = sc.config_name(cfg)
        return sc.score_problem(p, cfg, truth)

    r10 = run(sp.SolverConfig(scale=1.0))
    lost = [l for l in r10["lost"] if np.hypot(*(np.asarray(l["position"]) - GATE_ROOT)) < 1e-3]
    gates["strict_1.0_step0_searched_23283"] = {
        "pass": r10["searched_per_step"][0] == 23283,
        "value": r10["searched_per_step"][0],
    }
    gates["strict_1.0_step0_kept_5"] = {
        "pass": r10["kept_per_step"][0] == 5,
        "value": r10["kept_per_step"][0],
    }
    gates["strict_1.0_loses_root_at_step0"] = {
        "pass": bool(lost and lost[0]["lost_step"] == 0 and lost[0]["lost_stage"] == "search"),
        "lost": lost,
    }
    r025 = run(sp.SolverConfig(scale=0.25))
    gates["strict_0.25_finds_root"] = {
        "pass": not any(
            np.hypot(*(np.asarray(l["position"]) - GATE_ROOT)) < 1e-3 for l in r025["lost"]
        ),
        "lost": r025["lost"],
    }
    rf = run(sp.SolverConfig(scale=1.0, keep="fraction", f=0.1))
    gates["fraction_0.1_at_1.0_finds_root"] = {
        "pass": not any(
            np.hypot(*(np.asarray(l["position"]) - GATE_ROOT)) < 1e-3 for l in rf["lost"]
        ),
        "lost": rf["lost"],
    }
    gates["all_pass"] = bool(
        gates["exact_reproduction"]
        and all(v["pass"] for k_, v in gates.items() if isinstance(v, dict) and "pass" in v)
    )
    (cs.RESULTS / "sanity_gates.json").write_text(json.dumps(gates, indent=1))
    for k_, v in gates.items():
        if isinstance(v, dict) and "pass" in v:
            print(f"  gate {k_:<36} {'PASS' if v['pass'] else 'FAIL'}  {v.get('value', '')}")
    return gates


# ----------------------------------------------------------------------------- baseline
SHARD_DIR = sc.SCORE_DIR / "_shards"


def run_case(case, n, cluster_scales=CLUSTER_SCALES, shard=None):
    """shard=(k, m): score problems k, k+m, ... only and write the rows to one shard file;
    ``--merge`` then writes the per-config score files once every shard is done."""
    t0 = time.time()
    probs = cs.get_problems(case, n=n)
    if shard is not None:
        probs = probs[shard[0] :: shard[1]]
    truth = tr.load_truth(case)
    missing = [p for p in probs if p.truth_key not in truth["problems"]]
    if missing:
        progress(f"baseline {case}: computing truth for {len(missing)} problems first")
        truth = tr.compute(case, probs)
    cfgs = configs_for(case, cluster_scales)
    rows = {c.name: [] for c in cfgs}
    for i, p in enumerate(probs):
        rec = truth["problems"][p.truth_key]
        centres = p.lensmap.profile_centres()
        for c in cfgs:
            rows[c.name].append(sc.score_problem(p, c, rec, centres=centres))
        if p.lensmap.cache is not None and case != "pandora":
            p.lensmap.cache.store.clear()
        if (i + 1) % 10 == 0:
            print(f"  {case}: {i + 1}/{len(probs)} problems ({time.time() - t0:.0f} s)", flush=True)
    if shard is not None:
        SHARD_DIR.mkdir(parents=True, exist_ok=True)
        (SHARD_DIR / f"{case}__shard{shard[0]}of{shard[1]}.json").write_text(
            json.dumps({"configs": {c.name: c.to_dict() for c in cfgs}, "rows": rows})
        )
        progress(
            f"baseline {case} shard {shard[0]}/{shard[1]}: {len(probs)} problems x {len(cfgs)} configs "
            f"in {time.time() - t0:.0f} s"
        )
        return None
    summ = {}
    for c in cfgs:
        s = sc.write_scores(case, c, rows[c.name])
        summ[c.name] = s
        print(sc.table_line(case, c.name, s), flush=True)
    progress(
        f"baseline {case}: {len(probs)} problems x {len(cfgs)} configs in {time.time() - t0:.0f} s"
    )
    return summ


def merge(case):
    """Merge results/scores/_shards/<case>__shard*.json into per-config score files."""
    files = sorted(SHARD_DIR.glob(f"{case}__shard*of*.json"))
    m = {int(f.stem.split("of")[-1]) for f in files}
    if len(m) != 1 or len(files) != m.pop():
        raise SystemExit(f"incomplete shard set for {case}: {[f.name for f in files]}")
    parts = [json.loads(f.read_text()) for f in files]
    for name, cfgd in parts[0]["configs"].items():
        rows = sorted((r for p in parts for r in p["rows"][name]), key=lambda r: r["label"])
        cfg = sp.SolverConfig(**{k: v for k, v in cfgd.items()})
        s = sc.write_scores(case, cfg, rows, extra={"shards": [f.name for f in files]})
        print(sc.table_line(case, name, s), flush=True)
    progress(f"baseline {case}: merged {len(files)} shards")


def collect():
    """Rebuild results/baseline_summary.json and baseline_table.txt from results/scores/*.json."""
    allsum, lines = {}, []
    order = {c: i for i, c in enumerate(cs.CASES)}
    files = sorted(
        sc.SCORE_DIR.glob("*__*.json"), key=lambda p: (order.get(p.name.split("__")[0], 99), p.name)
    )
    for f in files:
        d = json.loads(f.read_text())
        allsum.setdefault(d["case"], {})[d["config_name"]] = d["summary"]
        lines.append(sc.table_line(d["case"], d["config_name"], d["summary"]))
    (cs.RESULTS / "baseline_summary.json").write_text(json.dumps(allsum, indent=1))
    (cs.RESULTS / "baseline_table.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return allsum


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="galaxy,galaxy_subhalo,simple,viz_cluster,pandora")
    ap.add_argument("--gates-only", action="store_true")
    ap.add_argument("--no-gates", action="store_true")
    ap.add_argument("--pandora-scales", default=",".join(str(s) for s in CLUSTER_SCALES))
    ap.add_argument(
        "--collect",
        action="store_true",
        help="only rebuild the summary from results/cluster/image_plane/point_solver/scores",
    )
    ap.add_argument("--shard", default=None, help="k/m: score every m-th problem from k (one case)")
    ap.add_argument("--merge", default=None, help="case: merge its shard files, then collect")
    a = ap.parse_args()
    if a.collect:
        collect()
        return
    if a.merge:
        merge(a.merge)
        collect()
        return
    shard = tuple(int(x) for x in a.shard.split("/")) if a.shard else None
    if not a.no_gates:
        g = sanity_gates()
        progress(f"sanity gates: {'ALL PASS' if g['all_pass'] else 'SOME FAIL'}")
        if a.gates_only:
            return
    for case in a.cases.split(","):
        scales = (
            tuple(float(x) for x in a.pandora_scales.split(","))
            if case == "pandora"
            else CLUSTER_SCALES
        )
        run_case(case, cs.DEFAULT_COUNTS[case], scales, shard=shard)
    if shard is None:
        collect()


if __name__ == "__main__":
    main()
