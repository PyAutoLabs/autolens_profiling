"""Phase 7 tables from results/phase7/val_<set>__<cfg>.json and planted_*.json (markdown on stdout).

usage: python phase7_tables.py val <cfg> <set,set,...> [--half tune|val]
       python phase7_tables.py planted <cfg> <set,...>
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import json
import sys

import numpy as np

import cases as cs

OUT = cs.RESULTS / "phase7"


def flagged(r):
    return bool(r.get("refused") or r.get("overflow") or (r.get("n_unresolved") or 0) > 0)


def val_row(name, cfg, half=None):
    f = OUT / f"val_{name}__{cfg}.json"
    if not f.exists():
        f = cs.RESULTS / "phase6" / f"val_{name}__{cfg}.json"
    d = json.loads(f.read_text())
    s, rows = d["summary"], d["rows"]
    if half:
        import cases_phase7 as C7

        rows = {k: v for k, v in rows.items() if C7.half_of(k) == half}
    ok = [r for r in rows.values() if not r["refused"]]
    n = len(rows)
    fl = sum(flagged(r) for r in rows.values())
    pk = [r.get("n_pass_max") or 0 for r in ok]
    out = {
        "set": name + (f" ({half})" if half else ""),
        "problems": n,
        "refused": sum(r["refused"] for r in rows.values()),
        "search": sum(bool(r.get("search_overflow")) for r in ok),
        "newton": sum(bool(r.get("newton_overflow")) for r in ok),
        "cut": sum(bool(r.get("cut_overflow")) for r in ok),
        "unres": sum((r.get("n_unresolved") or 0) > 0 for r in ok),
        "flagged": fl,
        "rate": fl / max(n, 1),
        "peak": max(pk or [0]),
        "peak_med": float(np.median(pk or [0])),
        "peak_p90": float(np.percentile(pk or [0], 90)),
        "wall_s": s.get("wall_s"),
        "load": s.get("load"),
        "per_problem_ms": 1e3 * s.get("wall_s", 0) / max(s["problems"], 1),
    }
    if "oracle" in s:
        o = s["oracle"]
        out.update(
            truth=f"{o['roots_in_field_accepted_problems']} (oracle)",
            lost=o["lost_in_field"],
            silent=o["silent_losses"],
            spur=o["spurious"],
            dup=o["duplicates"],
            lost_flagged=o["lost_in_flagged_problems"],
        )
    if "vs_numpy" in s:
        v = s["vs_numpy"]
        ex = v.get("examples", [])
        if half:
            ex = [e for e in ex if C7.half_of(e["label"]) == half]
            out.update(
                truth="(NumPy; see full set)",
                lost=sum(e["lost"] for e in ex),
                silent=sum(e["lost"] for e in ex if not e["flagged"]),
                spur=sum(e["extra"] for e in ex),
                dup="-",
                lost_flagged=sum(e["lost"] for e in ex if e["flagged"]),
            )
        elif "oracle" not in s:
            out.update(
                truth=f"{v['numpy_images']} (NumPy, {v['compared']} pr.)",
                lost=v["lost"],
                silent=v["silent"],
                spur=v["extra"],
                dup="-",
                lost_flagged=v["lost"] - v["silent"],
            )
        else:
            out["truth"] += (
                f"; NumPy {v['compared']} pr. lost {v['lost']} silent {v['silent']} extra {v['extra']}"
            )
    if "fallback" in s and not half:
        fb = s["fallback"]
        out["fallback"] = (
            f"{fb['flagged']} -> {fb['still_flagged']}, lost {fb.get('oracle_lost', fb.get('numpy_lost', 0))} "
            f"(silent {fb.get('oracle_silent', fb.get('numpy_silent', 0))})"
        )
    elif half:
        out["fallback"] = "(full set)"
    else:
        out["fallback"] = "-"
    return out


def md_val(rows):
    h = (
        "| set | problems | in-field images (truth) | lost in field | SILENT | spurious | dup | overflow search / Newton / cut | "
        "unresolved | flagged (rate) | lost in flagged solves | peak kept (median / p90) | fallback: flagged -> still flagged, lost | wall s (load) |"
    )
    print(h)
    print("|" + "---|" * 14)
    for r in rows:
        print(
            f"| {r['set']} | {r['problems']} | {r.get('truth', '-')} | {r.get('lost', '-')} | **{r.get('silent', '-')}** | "
            f"{r.get('spur', '-')} | {r.get('dup', '-')} | {r['search']} / {r['newton']} / {r['cut']} | {r['unres']} | "
            f"{r['flagged']} ({100 * r['rate']:.1f} %) | {r.get('lost_flagged', '-')} | {r['peak']} ({r['peak_med']:.0f} / "
            f"{r['peak_p90']:.0f}) | {r['fallback']} | {r['wall_s']:.0f} ({r['load']:.1f}) |"
        )


def planted_row(name, cfg, tag=""):
    f = OUT / f"planted_{name}__{cfg}{tag}.json"
    d = json.loads(f.read_text())
    kinds = "; ".join(
        f"{k} {v['bright']}/{v['lost']}/{v['silent']}" for k, v in d["by_kind"].items()
    )
    return (
        f"| {name} | {d['problems']} | {d['planted']} | {d['bright_in_field']} | {d['mu_0.1_0.3']} | {d['lost']} | "
        f"**{d['silent']}** | {d['flagged_solves']} | {json.dumps(d.get('causes', {}))} | {kinds} |"
    )


def _main():
    cmd, cfg, sets = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
    half = sys.argv[5] if len(sys.argv) > 5 and sys.argv[4] == "--half" else None
    if cmd == "val":
        md_val([val_row(s, cfg, half) for s in sets])
    elif cmd == "val7":
        md_val7(val7_rows(cfg, sets, half))
    elif cmd == "sweep":
        sweep_table(cfg.split(","))
    else:
        tag = sys.argv[4] if len(sys.argv) > 4 else ""
        print(
            "| set | problems | planted | |mu| > 0.1 in field | of which |mu| in (0.1, 0.3] | lost | SILENT | flagged solves | causes | by kind (bright / lost / silent) |"
        )
        print("|" + "---|" * 10)
        for s in sets:
            print(planted_row(s, cfg, tag))


def val7_rows(cfg, sets, half=None):
    """Part C / B table rows from val7 outputs (cfg = the repaired rule config)."""
    out = []
    for name in sets:
        f = OUT / f"val_{name}__{cfg}.json"
        if not f.exists():
            out.append({"set": name, "missing": True})
            continue
        d = json.loads(f.read_text())
        s, rows = d["summary"], d["rows"]
        r = val_row(name, cfg, half)
        if "vs_numpy" in s and "oracle" not in s and not half:
            v = s["vs_numpy"]
            r["dup"] = v.get("dup", "-")
            r["lost_flagged"] = v.get("lost_flagged", r.get("lost_flagged"))
        b = s.get("base", {})
        r["before_lost_flagged"] = b.get(
            "oracle_lost_in_flagged", b.get("numpy_lost_in_flagged", "-")
        )
        r["changed"] = b.get("changed_problems", "-")
        r["base_spur"] = b.get("oracle_spurious", b.get("numpy_extra", "-"))
        r["base_dup"] = b.get("oracle_duplicates", b.get("numpy_dup", "-"))
        u = s.get("uncertified_check", {})
        r["uncert"] = (
            f"{s.get('images_uncertified', 0)} ({s.get('repair_images', 0)} repair); checked {u.get('checked_repair', 0)} + "
            f"{u.get('checked_other', 0)}, not real {u.get('not_real_repair', 0)} + {u.get('not_real_other', 0)}"
        )
        r["slots"] = s.get("slots_K")
        out.append(r)
    return out


def md_val7(rows):
    print(
        "| set | problems | slots | in-field images (truth) | lost in field | SILENT | spurious: base -> repair | dup: base -> repair | overflow search / Newton / cut | "
        "unresolved | flagged (rate) | lost in flagged solves: base -> repair | peak kept (median / p90) | fallback | "
        "uncertified returned (repair); dense-search check | outputs changed by repair | wall s (load) |"
    )
    print("|" + "---|" * 17)  # spurious and dup columns: base (no repair) -> with repair
    for r in rows:
        if r.get("missing"):
            print(f"| {r['set']} | (not run) |" + " |" * 15)
            continue
        print(
            f"| {r['set']} | {r['problems']} | {r['slots']} | {r.get('truth', '-')} | {r.get('lost', '-')} | **{r.get('silent', '-')}** | "
            f"{r.get('base_spur', '-')} -> {r.get('spur', '-')} | {r.get('base_dup', '-')} -> {r.get('dup', '-')} | {r['search']} / {r['newton']} / {r['cut']} | {r['unres']} | "
            f"{r['flagged']} ({100 * r['rate']:.1f} %) | {r['before_lost_flagged']} -> {r.get('lost_flagged', '-')} | {r['peak']} "
            f"({r['peak_med']:.0f} / {r['peak_p90']:.0f}) | {r['fallback']} | {r['uncert']} | {r['changed']} | {r['wall_s']:.0f} ({r['load']:.1f}) |"
        )


def sweep_table(cfgs):
    """real_members_sweep: per member count N, per configuration: flagged (search overflow / unresolved), peak kept
    (median / max), wall per problem is not separable per N (one run), so the static cost is quoted instead."""
    print(
        "| configuration | N members | problems | flagged (search ovf / Newton ovf / cut ovf / unresolved) | peak kept median / p90 / max | lost vs NumPy (silent) |"
    )
    print("|---|---|---|---|---|---|")
    for cfg in cfgs:
        f = OUT / f"val_real_members_sweep__{cfg}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        rows = d["rows"]
        ex = {e["label"]: e for e in d["summary"].get("vs_numpy", {}).get("examples", [])}
        for n in (20, 50, 100, 188):
            rr = {l: r for l, r in rows.items() if f"n{n:03d}/" in l}
            pk = [r.get("n_pass_max") or 0 for r in rr.values()]
            lost = sum(ex[l]["lost"] for l in rr if l in ex)
            sil = sum(ex[l]["lost"] for l in rr if l in ex and not ex[l]["flagged"])
            print(
                f"| {cfg} | {n} | {len(rr)} | {sum(flagged(r) for r in rr.values())} ({sum(bool(r.get('search_overflow')) for r in rr.values())} / "
                f"{sum(bool(r.get('newton_overflow')) for r in rr.values())} / {sum(bool(r.get('cut_overflow')) for r in rr.values())} / "
                f"{sum((r.get('n_unresolved') or 0) > 0 for r in rr.values())}) | {np.median(pk):.0f} / {np.percentile(pk, 90):.0f} / {max(pk)} | "
                f"{lost} ({sil}) |"
            )


if __name__ == "__main__" and sys.argv[1] != "flagcmp":
    _main()


def flag_compare(cfg, sets, ref="K512_s0.01_ck_kn64_cc512_sr4_cr1024_mf0.1_p5_pc_kc_fs512_fc_co"):
    """2026-12-02: per set, flagged problems of the rule run vs the second freeze (phase-6 / phase-7 stored runs) on the same
    labels: both / rule only / freeze only."""
    print(
        "| set | problems | flagged rule | flagged second freeze | both | rule only | freeze only |"
    )
    print("|---|---|---|---|---|---|---|")
    for name in sets:
        f = OUT / f"val_{name}__{cfg}.json"
        if not f.exists():
            continue
        rows = json.loads(f.read_text())["rows"]
        base = __import__("re").sub(r"_sub\d+$", "", name)
        g = None
        for gg in (
            OUT / f"val_{base}__{ref}.json",
            cs.RESULTS / "phase6" / f"val_{base}__{ref}.json",
        ):
            if gg.exists():
                g = gg
                break
        if g is None:
            print(
                f"| {name} | {len(rows)} | {sum(flagged(r) for r in rows.values())} | (no stored run) | | | |"
            )
            continue
        old = json.loads(g.read_text())
        old = old.get("rows") or {r["label"]: r for r in old["problems"]}
        a = {l for l, r in rows.items() if flagged(r)}
        b = {l for l in rows if l in old and flagged(old[l])}
        print(
            f"| {name} | {len(rows)} | {len(a)} | {len(b)} | {len(a & b)} | {len(a - b)} | {len(b - a)} |"
        )


if __name__ == "__main__" and sys.argv[1] == "flagcmp":
    flag_compare(sys.argv[2], sys.argv[3].split(","))
