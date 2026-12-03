"""Build the tables of results/seed_family_summary.md from results/seed_runs/final__<case>.json and the
triangle baseline scores (results/scores/<case>__A0_*). Prints markdown to stdout; the prose around it
is written by hand.

usage: python seed_summary.py
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import json

import cases as cs

OUT = cs.RESULTS / "seed_runs"
CASES = ("galaxy", "galaxy_subhalo", "simple", "viz_cluster", "pandora")


def baseline(case):
    rows = []
    for p in sorted((cs.RESULTS / "scores").glob(f"{case}__A0_*_nd1_r0_D*.json")):
        d = json.loads(p.read_text())
        s = d["summary"]
        e = s["evals_mean_per_problem"]
        rows.append(
            {
                "name": d["config_name"],
                "lost": s["lost"],
                "roots": s["roots"],
                "spurious": s["spurious"],
                "duplicates": s["duplicates"],
                "evals": e["step0"] + e["later"] + e["finish"],
                "step0": e["step0"],
                "max_kept": s.get("max_kept"),
            }
        )
    return rows


def final_rows(case):
    rows = []
    for p in sorted(OUT.glob(f"final__{case}.json")) + sorted(OUT.glob(f"final__{case}__o*.json")):
        rows += json.loads(p.read_text())
    return sorted(rows, key=lambda r: (r["setting"], r["offset"]))


def main():
    print("### Proposed settings, every case, three lattice offsets\n")
    print(
        "Cost in JAX-equivalent deflection evaluations (value 1, value + Jacobian 3). seed/model is paid once per "
        "lens model; amort/src = seed/model x models / sources + Newton/src.\n"
    )
    print(
        "| case | setting | offset | lost/roots | spurious | unmatched_real | dup | parity bad | seed pts/model | "
        "seed evals/model | Newton pt-iters/src | Newton evals/src | amort evals/src | cand mean (max) | "
        "overflow max |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for case in CASES:
        for r in final_rows(case):
            m, mx, c = r["stats_mean"], r["stats_max"], r["cost"]
            print(
                f"| {case} | {r['setting']} | {r['offset'][0]:g},{r['offset'][1]:g} | {r['lost']}/{r['roots']} | "
                f"{r['spurious']} | {r['unmatched_real']} | {r['duplicates']} | {r['parity_mismatch']}/"
                f"{r['parity_checked']} | {m.get('seed_points', 0):.0f} | {m.get('seed_jaxeq', 0):.0f} | "
                f"{m.get('newton_pt_iters', 0):.0f} | {m.get('newton_jaxeq', 0):.0f} | "
                f"{c['total_jaxeq_per_source_amortised']:.0f} | {m.get('cand', 0):.1f} ({mx.get('cand', 0):.0f}) | "
                f"{mx.get('overflow', 0):.0f} |"
            )
    print(
        "\n### Triangle baseline (library-equivalent A0, nd1, r0; NumPy evaluation counts per problem)\n"
    )
    print(
        "| case | config | lost/roots | spurious | dup | evals/problem (step0 + later + finish) |"
    )
    print("|---|---|---|---|---|---|")
    for case in CASES:
        for b in baseline(case):
            print(
                f"| {case} | {b['name']} | {b['lost']}/{b['roots']} | {b['spurious']} | {b['duplicates']} | "
                f"{b['evals']:.0f} |"
            )
    print("\n### Every remaining lost root\n")
    for case in CASES:
        for r in final_rows(case):
            for d in r["diagnoses"]:
                print(
                    f"- {case}, {r['setting']}, offset {r['offset'][0]:g},{r['offset'][1]:g}: {d['label']} "
                    f"({d['position'][0]:.3f}, {d['position'][1]:.3f}), mu {d['mu']:.2f}, "
                    f'{d["dist_centre"]:.3f}" from a profile centre, other root {d["dist_other_root"]:.3f}" away: '
                    f'{d["why"]} (nearest seed {d["nearest_seed"]["dist"]:.3f}", spacing '
                    f'{d["nearest_seed"]["spacing"]:.3f}"; {d.get("near_seeds_reaching", 0)}/'
                    f"{d.get('near_seeds', 0)} seeds within 3 spacings converge to it)"
                )
    print("\n### unmatched_real (real roots the oracle did not list)\n")
    for case in CASES:
        for r in final_rows(case):
            for u in r["unmatched_real_list"]:
                print(
                    f"- {case}, {r['setting']}, offset {r['offset']}: {u['label']} ({u['position'][0]:.4f}, "
                    f'{u["position"][1]:.4f}) residual {u["residual"]:.1e}, {u["dist_nearest_centre"]:.3f}" from a '
                    f"centre, nearest oracle root {u['dist_nearest_oracle_root']}"
                )


if __name__ == "__main__":
    main()
