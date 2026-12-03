"""Tables for results/certified_summary.md from results/certified/*.json, the A0 baselines and the truth.

usage: python report_certified.py  -> writes results/certified_tables.md and prints it
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import glob
import json
from pathlib import Path

import numpy as np

import cases as cs

R = cs.RESULTS
CASES = ("galaxy", "galaxy_subhalo", "simple", "viz_cluster", "pandora")
BASE = {
    "galaxy": ("0.2", "0.05"),
    "galaxy_subhalo": ("0.2", "0.05"),
    "simple": ("1", "0.1"),
    "viz_cluster": ("1", "0.1"),
    "pandora": ("1", "0.1"),
}


def load_runs():
    runs = {}
    for f in sorted(glob.glob(str(R / "certified" / "*.json"))):
        d = json.loads(Path(f).read_text())
        runs[(d["summary"]["case"], d["summary"]["name"])] = d
    return runs


def oracle_cost(case):
    t = json.loads((R / "truth" / f"{case}.json").read_text())["problems"]
    lat = [sum(v["lattice_points"].values()) for v in t.values()]
    wall = [v["oracle_wall_s"] for v in t.values()]
    h = sorted({v["h"] for v in t.values()})
    box = t[next(iter(t))]["box"]
    return float(np.mean(lat)), float(np.mean(wall)), h, box


def baseline(case, s):
    f = R / "scores" / f"{case}__A0_s{s}_nd1_r0_D0.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())["summary"]
    e = d["evals_mean_per_problem"]
    kept = [max(p["kept_per_step"]) for p in json.loads(f.read_text())["problems"]]
    return {
        "lost": d["lost"],
        "roots": d["roots"],
        "step0": e["step0"],
        "later": e["later"],
        "finish": e["finish"],
        "total": sum(e.values()),
        "max_kept": d["max_kept"],
        "median_peak_kept": float(np.median(kept)),
        "problems": d["problems"],
    }


def per_level(details):
    L = max((len(d["kept_per_level"]) for d in details), default=0)
    rows = []
    for k in range(L):
        kept = [d["kept_per_level"][k] for d in details if len(d["kept_per_level"]) > k]
        ev = [d["evals_per_level"][k] for d in details if len(d["evals_per_level"]) > k]
        srch = [d["searched_per_level"][k] for d in details if len(d["searched_per_level"]) > k]
        rows.append(
            (k, max(kept), float(np.median(kept)), float(np.mean(ev)), float(np.median(srch)))
        )
    return rows


def main():
    runs = load_runs()
    out = []
    w = out.append
    w("## Main runs (mode full, no offset)\n")
    w(
        "| case | config | problems | oracle roots | found | lost (fate) | certified not in oracle | unresolved cells (problems) | peak kept max / median | evals/problem: step0 + later + finish = total |"
    )
    w("|---|---|---|---|---|---|---|---|---|---|")
    for (case, name), d in runs.items():
        s = d["summary"]
        if (
            s["config"]["mode"] != "full"
            or list(s["config"]["offset"]) != [0.0, 0.0]
            or not s["config"]["classify"]
        ):
            continue
        sc = s["score_summary"]
        m = sc["stats_mean"]
        unres_p = sum(1 for p in d["problems"] if p["unresolved"])
        w(
            f"| {case} | {name} | {s['problems']} | {sc['roots']} | {sc['found']} | {sc['lost']} {s['lost_by_fate'] or ''} | "
            f"{sc['unmatched_real']} (+{sc['near_oracle_other']} near a sub-threshold oracle root) | "
            f"{int(sc['stats_total'].get('n_unresolved', 0))} ({unres_p}) | {s['peak_kept_max']} / {s['peak_kept_median']:.0f} | "
            f"{m.get('evals_step0', 0):.0f} + {m.get('evals_later', 0):.0f} + {m.get('evals_finish', 0):.0f} = {m.get('evals_total', 0):.0f} |"
        )
    w("\n## Cost against the library-equivalent triangle baseline (A0, nd1, D0) and the oracle\n")
    w(
        "| case | certified config | cert evals/problem | cert peak kept (max / median) | A0 scale | A0 lost/roots | A0 evals/problem (step0 + later + finish) | A0 peak kept (max / median) | oracle lattice points/problem | oracle wall s/problem | oracle h |"
    )
    w("|---|---|---|---|---|---|---|---|---|---|---|")
    for case in CASES:
        try:
            lat, wall, h, box = oracle_cost(case)
        except FileNotFoundError:
            continue
        for (c, name), d in runs.items():
            s = d["summary"]
            if (
                c != case
                or s["config"]["mode"] != "full"
                or list(s["config"]["offset"]) != [0.0, 0.0]
                or not s["config"]["classify"]
            ):
                continue
            m = s["score_summary"]["stats_mean"]
            for bs in BASE[case]:
                b = baseline(case, bs)
                bt = (
                    (
                        f"{b['lost']}/{b['roots']} | {b['step0']:.0f} + {b['later']:.0f} + {b['finish']:.0f} = {b['total']:.0f} | "
                        f"{b['max_kept']} / {b['median_peak_kept']:.0f}"
                    )
                    if b
                    else "n/a | n/a | n/a"
                )
                w(
                    f"| {case} | {name} | {m.get('evals_total', 0):.0f} | {s['peak_kept_max']} / {s['peak_kept_median']:.0f} | {bs} | {bt} | "
                    f"{lat:.0f} | {wall:.1f} | {h} |"
                )
    w("\n## Kept triangles and evaluations per level (main runs)\n")
    for (case, name), d in runs.items():
        s = d["summary"]
        if (
            s["config"]["mode"] != "full"
            or list(s["config"]["offset"]) != [0.0, 0.0]
            or not s["config"]["classify"]
        ):
            continue
        rows = per_level(d["problems"])
        w(f"**{case} {name}**: level: kept max / median, mean evals, median searched")
        w("")
        w(" ".join(f"L{k}: {mx}/{md:.0f}, {ev:.0f}ev, {sr:.0f}s;" for k, mx, md, ev, sr in rows))
        w("")
    w("\n## Ablations and lattice offset (no classification unless noted)\n")
    w(
        "| case | config | problems | sum over levels of kept (mean per problem) | peak kept max / median | oracle roots excluded | oracle roots found (if classified) |"
    )
    w("|---|---|---|---|---|---|---|")
    for (case, name), d in runs.items():
        s = d["summary"]
        if (
            s["config"]["mode"] == "full"
            and list(s["config"]["offset"]) == [0.0, 0.0]
            and s["config"]["classify"]
        ):
            continue
        tot = float(np.mean([sum(p["kept_per_level"]) for p in d["problems"]]))
        exc = sum(sum(f.startswith("excluded") for f in p["target_fate"]) for p in d["problems"])
        found = (
            f"{s['score_summary']['found']}/{s['score_summary']['roots']}"
            if s["config"]["classify"]
            else "-"
        )
        w(
            f"| {case} | {name} | {s['problems']} | {tot:.1f} | {s['peak_kept_max']} / {s['peak_kept_median']:.0f} | {exc} | {found} |"
        )
    # the matching full runs for the ablation reference
    w("\nReference (mode full, same scales):\n")
    for (case, name), d in runs.items():
        s = d["summary"]
        if (
            s["config"]["mode"] == "full"
            and list(s["config"]["offset"]) == [0.0, 0.0]
            and s["config"]["classify"]
        ):
            tot = float(np.mean([sum(p["kept_per_level"]) for p in d["problems"]]))
            w(
                f"- {case} {name}: sum kept {tot:.1f}, peak {s['peak_kept_max']} / {s['peak_kept_median']:.0f}"
            )
    w("\n## Certified roots the oracle does not have (|mu| > 0.1)\n")
    n = 0
    for (case, name), d in runs.items():
        for a in d["summary"]["adjudication"]:
            n += 1
            w(
                f"- {case} {name} {a['label']}: position ({a['position'][0]:.6f}, {a['position'][1]:.6f}), mu {a['mu']:.4g} "
                f"(FD {a['mu_fd'][0]:.4g}), residual {a['residual']:.1e}, ball rho {a['rho']:.1e} kappa {a['kappa']:.2f}, "
                f"nearest oracle root (any) {a['dist_nearest_oracle_root_any']}, nearest centre {a.get('dist_nearest_centre')}, "
                f"local search: {a['local_roots_found']} roots, verdict: **{a['verdict']}**"
            )
    if not n:
        w("- none")
    w("\n## Unresolved cells\n")
    n = 0
    for (case, name), d in runs.items():
        for p in d["problems"]:
            for u in p["unresolved"]:
                n += 1
                if n <= 40:
                    w(
                        f"- {case} {name} {p['label']}: centroid ({u['centroid'][0]:.5f}, {u['centroid'][1]:.5f}), det signs "
                        f"{u['det_signs']}, leftover {u['n_leftover_descendants']} cells of side {u['leftover_side']}, "
                        f"nearest zero-core centre {u['dist_nearest_zero_core_centre']}"
                    )
    if not n:
        w("- none")
    elif n > 40:
        w(f"- ... {n - 40} more (see results/cluster/image_plane/point_solver/certified/*.json)")
    txt = "\n".join(out)
    (R / "certified_tables.md").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
