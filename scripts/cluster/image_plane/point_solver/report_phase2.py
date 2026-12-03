"""Phase 2 (2026-11-29) tables: the 18-set grid with the fixed (ball-test) finish, and the wild prior-draw sets.

usage: python report_phase2.py grid | wild | all

grid: reads results/certified_jax/<set>__JAXB_<cfg>.json for the 18 sets and the 9 phase-2 configs. A file
written before the fix (solver_certified_jax.py 2026-11-29 00:45) is STALE and is reported as missing.
wild: reads results/certified_jax/wild/<set>__<cfg>.json.
Writes results/certified_jax/phase2_tables.md and phase2_tables.json.
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import datetime as dt
import json
import sys

import numpy as np

import cases as cs

OUT = cs.RESULTS / "certified_jax"
FIX = dt.datetime(
    2026, 11, 29, 0, 46
).timestamp()  # first result written with the ball-test finish: 00:49
SETS = [
    "galaxy",
    "galaxy_subhalo",
    "simple",
    "viz_cluster",
    "pandora",
    "field_edge",
    "galaxy_fresh",
    "galaxy_subhalo_fresh",
    "high_mag_pandora",
    "high_mag_viz",
    "member_size",
    "member_sweep",
    "open_fold_cluster",
    "open_fold_galaxy",
    "simple_fresh",
    "smooth_control",
    "two_plane",
    "viz_cluster_fresh",
]
CONFIGS = [
    "K256_s0.01_ck_kn32",
    "K256_s0.01_cf_kn32",
    "K128_s0.01_ck_kn32",
    "K64_s0.01_ck_kn32",
    "K32_s0.01_ck_kn32",
    "K256_s0.03_ck_kn32",
    "K128_s0.03_ck_kn32",
    "K64_s0.03_ck_kn32",
    "K32_s0.03_ck_kn32",
]
WILD = ["wild_galaxy", "wild_cluster", "wild_pandora"]
WILD_CFG = ["K64_s0.01_ck_kn32", "K128_s0.01_ck_kn32", "K256_s0.01_ck_kn32", "K512_s0.01_ck_kn32"]


def grid(configs=CONFIGS, sets=SETS):
    lines, js = ["## 18-set grid, fixed finish (ball test)\n"], {}
    tot_lines = [
        "\n### Totals over the 18 sets\n",
        "| config | problems accepted | roots | lost in field | SILENT | silent (strict flag) | lost in flagged | "
        "overflow | newton overflow | n_unres>0 | non-singular n_unres>0 | peak kept | median per-problem peak | sets missing |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for cfg in configs:
        lines += [
            f"\n### {cfg}\n",
            "| set | accepted / refused | roots | lost in field | lost outside | SILENT | silent strict | overflow | "
            "n_unres>0 | non-singular | peak kept | median peak | max need Newton |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        T = dict(
            acc=0,
            roots=0,
            lif=0,
            sil=0,
            sils=0,
            lfl=0,
            ovf=0,
            novf=0,
            unr=0,
            uns=0,
            peak=0,
            med=[],
            miss=[],
        )
        for s in sets:
            f = OUT / f"{s}__JAXB_{cfg}.json"
            if not f.exists() or f.stat().st_mtime < FIX:
                lines.append(
                    f"| {s} | {'STALE' if f.exists() else 'missing'} | | | | | | | | | | | |"
                )
                T["miss"].append(s)
                continue
            d = json.loads(f.read_text())
            r, P = d["summary"], d["problems"]
            peaks = [p["n_pass_max"] for p in P if not p["refused"]]
            js[f"{s}|{cfg}"] = {
                k: r[k]
                for k in (
                    "n_accepted_problems",
                    "refused",
                    "roots_accepted_problems",
                    "lost_in_field",
                    "lost_outside_field",
                    "silent_losses",
                    "silent_losses_strict",
                    "overflow_problems",
                    "unresolved_problems",
                    "unresolved_nonsingular_problems",
                    "peak_pass_max",
                    "median_peak_pass",
                    "max_need_newton",
                    "newton_overflow_problems",
                    "lost_in_flagged_problems",
                    "spurious",
                    "duplicates",
                )
            } | {"load": r.get("load_avg")}
            lines.append(
                f"| {s} | {r['n_accepted_problems']} / {r['refused']} | {r['roots_accepted_problems']} | {r['lost_in_field']} | "
                f"{r['lost_outside_field']} | **{r['silent_losses']}** | {r['silent_losses_strict']} | {r['overflow_problems']} | "
                f"{r['unresolved_problems']} | {r['unresolved_nonsingular_problems']} | {r['peak_pass_max']} | "
                f"{r['median_peak_pass']:.0f} | {r['max_need_newton']} |"
            )
            T["acc"] += r["n_accepted_problems"]
            T["roots"] += r["roots_accepted_problems"]
            T["lif"] += r["lost_in_field"]
            T["sil"] += r["silent_losses"]
            T["sils"] += r["silent_losses_strict"]
            T["lfl"] += r["lost_in_flagged_problems"]
            T["ovf"] += r["overflow_problems"]
            T["novf"] += r["newton_overflow_problems"]
            T["unr"] += r["unresolved_problems"]
            T["uns"] += r["unresolved_nonsingular_problems"]
            T["peak"] = max(T["peak"], r["peak_pass_max"])
            T["med"] += peaks
        med = float(np.median(T["med"])) if T["med"] else float("nan")
        lines.append(
            f"| **total** | {T['acc']} | {T['roots']} | {T['lif']} | | **{T['sil']}** | {T['sils']} | {T['ovf']} | {T['unr']} | "
            f"{T['uns']} | {T['peak']} | {med:.0f} | |"
        )
        tot_lines.append(
            f"| {cfg} | {T['acc']} | {T['roots']} | {T['lif']} | **{T['sil']}** | {T['sils']} | {T['lfl']} | {T['ovf']} | "
            f"{T['novf']} | {T['unr']} | {T['uns']} | {T['peak']} | {med:.0f} | {', '.join(T['miss']) or '-'} |"
        )
        js[f"total|{cfg}"] = {k: v for k, v in T.items() if k != "med"} | {"median_peak": med}
    return tot_lines + lines, js


def wild():
    lines = [
        "\n## Wild prior draws, fixed finish\n",
        "| set | config | problems | overflow | search overflow | newton overflow | n_unres>0 | peak kept median / p95 / p99 / max | wall s | load |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    js = {}
    for s in WILD:
        for cfg in WILD_CFG:
            f = OUT / "wild" / f"{s}__{cfg}.json"
            if not f.exists():
                lines.append(f"| {s} | {cfg} | missing | | | | | | | |")
                continue
            d = json.loads(f.read_text())
            acc = [r for r in d["rows"].values() if not r["refused"]]
            pk = np.array([r["n_pass_max"] for r in acc])
            row = {
                "problems": len(d["rows"]),
                "accepted": len(acc),
                "overflow": sum(r["overflow"] for r in acc),
                "search_overflow": sum(r["search_overflow"] for r in acc),
                "newton_overflow": sum(r["newton_overflow"] for r in acc),
                "unresolved": sum(r["n_unresolved"] > 0 for r in acc),
                "peak": [
                    float(np.median(pk)),
                    float(np.percentile(pk, 95)),
                    float(np.percentile(pk, 99)),
                    int(pk.max()),
                ],
                "wall_s": d["wall_s"],
                "load": d["load"],
                "max_need_newton": max(r["n_need_newton"] for r in acc),
            }
            js[f"{s}|{cfg}"] = row
            n = len(acc)
            lines.append(
                f"| {s} | {cfg} | {n} | {row['overflow']} ({100 * row['overflow'] / n:.1f} %) | {row['search_overflow']} | "
                f"{row['newton_overflow']} | {row['unresolved']} ({100 * row['unresolved'] / n:.1f} %) | "
                f"{row['peak'][0]:.0f} / {row['peak'][1]:.0f} / {row['peak'][2]:.0f} / {row['peak'][3]} | {row['wall_s']:.0f} | {row['load']:.1f} |"
            )
    return lines, js


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    lines, js = [], {}
    if what in ("grid", "all"):
        l, j = grid()
        lines += l
        js["grid"] = j
    if what in ("wild", "all"):
        l, j = wild()
        lines += l
        js["wild"] = j
    txt = "\n".join(lines)
    (OUT / "phase2_tables.md").write_text(txt)
    (OUT / "phase2_tables.json").write_text(json.dumps(js, indent=1, default=float))
    print(txt)


if __name__ == "__main__":
    main()
