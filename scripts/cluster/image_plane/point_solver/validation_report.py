"""Build results/validation_summary.md from results/validation/*.json and the score files.

usage: python validation_report.py

The hand-written verdict paragraph is read from results/validation/verdict.md (inserted verbatim);
everything else is generated.
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import json
from collections import defaultdict

import numpy as np
from scipy.stats import beta as beta_dist

import cases_targeted as ct
import score_generic as sg
import truth as tr

V = ct.cs.RESULTS / "validation"
ORDER = (
    "open_fold_cluster",
    "open_fold_galaxy",
    "member_sweep",
    "member_size",
    "field_edge",
    "smooth_control",
    "two_plane",
    "high_mag_viz",
    "high_mag_pandora",
    "galaxy_fresh",
    "galaxy_subhalo_fresh",
    "simple_fresh",
    "viz_cluster_fresh",
)
NAMES = {
    "tri_prod": "triangle (prod)",
    "tri_fine": "triangle (fine)",
    "fast": "Fast",
    "adapt0": "Adaptive (0,0)",
    "adapt1": "Adaptive (0.31,0.73)",
    "cert": "Certified",
}


def cp_upper(k, n, conf=0.95):
    if n == 0:
        return float("nan")
    return 1.0 if k >= n else float(beta_dist.ppf(conf, k + 1, n - k))


def load(case):
    p = V / f"{case}.json"
    return json.loads(p.read_text()) if p.exists() else None


def scores(case, solver):
    p = sg.SCORE_DIR / f"{case}__V_{solver}.json"
    return json.loads(p.read_text()) if p.exists() else None


def ovf(row):
    o = row.get("overflow", {})
    if row["solver"].startswith("tri"):
        return f"kept>20: {o.get('problems_kept_over_20 (JAX cap)', 0)} (max {o.get('max_kept', 0):.0f})"
    if row["solver"] == "cert":
        return f">100: {o.get('problems_over_100', 0)}, >500: {o.get('problems_over_500', 0)}, aborted {o.get('aborted', 0)}"
    return f"{o.get('problems_overflowing_K', 0)} (max {o.get('max_overflow', 0):.0f} over K={o.get('K')})"


def set_table(case, d):
    t = tr.load_truth(case)
    probs = d["problems"]
    lines = [
        f"### {case}",
        "",
        f"{probs} problems, {d['models']} lens models, scale {d['scale']}; oracle box/h: "
        f"{_oracle_desc(t)}; unstable-truth problems: {len(d['unstable_truth'])}"
        + (
            f" ({', '.join(d['unstable_truth'][:6])}{' ...' if len(d['unstable_truth']) > 6 else ''})"
            if d["unstable_truth"]
            else ""
        ),
        "",
        "| solver | lost / roots | lost outside field | spurious | unmatched_real | duplicates | overflow | evals / problem | refused |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for s in ("tri_prod", "tri_fine", "fast", "adapt0", "adapt1", "cert"):
        r = d["rows"].get(s)
        if r is None:
            continue
        if "not_run" in r:
            lines.append(f"| {NAMES[s]} | not run ({r['not_run']}) | | | | | | | |")
            continue
        if r["refused"] and r["refused"] == probs:
            lines.append(
                f"| {NAMES[s]} | refused all {probs} problems | | | | | | | {r['refused']} |"
            )
            continue
        lines.append(
            f"| {NAMES[s]} | {r['lost_in_field']} / {r['roots'] - r['roots_outside_field']}"
            + (f" (+{r['roots_outside_field']} outside field)" if r["roots_outside_field"] else "")
            + f" | {r['lost_outside_field']} | {r['spurious']} | {r['unmatched_real']} | {r['duplicates']} | "
            f"{ovf(r)} | {r['evals_per_problem']:.0f} | {r['refused']} |"
        )
    lines.append("")
    return lines


def _oracle_desc(t):
    hs = defaultdict(int)
    for rec in t["problems"].values():
        key = f"{rec['box']} h {rec['h']}"
        if rec.get("local_boxes"):
            key += " + local h " + ",".join(sorted({f"{b['h']:g}" for b in rec["local_boxes"]}))
        hs[key] += 1
    return "; ".join(f"{k} ({v})" for k, v in hs.items())


def open_fold_analysis(case):
    """(i) inside sources: close pair found? vs d and separation; (ii) outside sources: false pairs."""
    t = tr.load_truth(case)
    probs = {p.label: p for p in ct.get_targeted(case)}
    out = ["", f"#### {case}: fold and cusp sources", ""]
    rows_by_solver = {
        s: scores(case, s) for s in ("tri_prod", "tri_fine", "fast", "adapt0", "adapt1", "cert")
    }
    lostpos = {
        s: {r["label"]: [l["position"] for l in r["lost"]] for r in sc["problems"]}
        for s, sc in rows_by_solver.items()
        if sc
    }
    spur = {
        s: {r["label"]: r["spurious_list"] + r["unmatched_real_list"] for r in sc["problems"]}
        for s, sc in rows_by_solver.items()
        if sc
    }
    # oracle count vs expected count
    mism = []
    pair_rows = defaultdict(lambda: defaultdict(list))
    seps = defaultdict(list)
    for lab, p in probs.items():
        rec = t["problems"].get(lab)
        if rec is None:
            continue
        acc = [r for r in rec["roots"] if r["accepted"]]
        if len(acc) != p.meta["expected_n"]:
            mism.append(
                (lab, len(acc), p.meta["expected_n"], p.meta["expected_how"], rec["stable"])
            )
        if p.meta["kind"] != "fold" or p.meta["side"] != "inside":
            continue
        thc = np.asarray(p.meta["theta_crit"])
        pos = np.asarray([r["position"] for r in acc]).reshape(-1, 2)
        dd = np.hypot(*(pos - thc).T)
        o = np.argsort(dd)[:2]
        if len(o) < 2:
            continue
        pair = pos[o]
        sep = float(np.hypot(*(pair[0] - pair[1])))
        mus = [abs(acc[i]["magnification"]) for i in o]
        d = (p.meta["caustic_kind"], p.meta["d"])
        seps[d].append(sep)
        for s, lp in lostpos.items():
            if lab not in lp:
                continue
            L = np.asarray(lp[lab]).reshape(-1, 2)
            miss = sum(1 for q in pair if len(L) and np.hypot(*(L - q).T).min() < 1e-6)
            pair_rows[s][d].append((miss, sep, min(mus)))
    out += [
        "(i) Inside sources (fold, inside side): images of the close pair missed, by d. "
        "sep = separation of the two oracle roots nearest the critical point.",
        "",
        '| caustic | d (") | problems | pair sep min-max (") | '
        + " | ".join(NAMES[s] for s in pair_rows)
        + " |",
        "|---|---|---|---|" + "---|" * len(pair_rows),
    ]
    for d in [(k, x) for k in ("tangential", "radial") for x in ct.D_FOLD]:
        if d not in seps:
            continue
        cells = []
        for s in pair_rows:
            v = pair_rows[s].get(d, [])
            nm = sum(m for m, _, _ in v)
            npairs_missed = sum(1 for m, _, _ in v if m)
            cells.append(f"{nm} imgs / {npairs_missed} pairs" if v else "-")
        out.append(
            f"| {d[0]} | {d[1]:g} | {len(seps[d])} | {min(seps[d]):.4f}-{max(seps[d]):.4f} | "
            + " | ".join(cells)
            + " |"
        )
    # separation at which each solver misses
    out.append("")
    for s, byd in pair_rows.items():
        miss_seps = [sep for v in byd.values() for m, sep, _ in v if m]
        ok_seps = [sep for v in byd.values() for m, sep, _ in v if not m]
        if miss_seps:
            out.append(
                f'- {NAMES[s]}: missed pair images at separations {min(miss_seps):.4f}-{max(miss_seps):.4f}"; '
                f'smallest fully found pair {min(ok_seps) if ok_seps else float("nan"):.4f}".'
            )
        else:
            out.append(
                f'- {NAMES[s]}: every close pair found (smallest separation {min(ok_seps) if ok_seps else float("nan"):.4f}").'
            )
    # (ii) false pairs on the outside side
    out += [
        "",
        "(ii) Outside sources (fold and cusp, outside side): returned images that are not roots "
        '(spurious: |beta(x) - beta_s| > 1e-8") or roots the oracle lacks.',
        "",
        '| solver | outside problems | problems with a non-root image | non-root images | of which within 0.1" of the critical point |',
        "|---|---|---|---|---|",
    ]
    for s, sp_ in spur.items():
        labs = [l for l, p in probs.items() if p.meta["side"] == "outside" and l in sp_]
        bad = [l for l in labs if sp_[l]]
        n_img = sum(len(sp_[l]) for l in labs)
        near = sum(
            1
            for l in labs
            for q in sp_[l]
            if np.hypot(*(np.asarray(q["position"]) - np.asarray(probs[l].meta["theta_crit"])))
            < 0.1
        )
        out.append(f"| {NAMES[s]} | {len(labs)} | {len(bad)} | {n_img} | {near} |")
    out += [
        "",
        f"Oracle accepted-root count vs expected count (caustic polygons): {len(mism)} mismatches"
        + (":" if mism else "."),
        "",
    ]
    for lab, n, e, how, st in mism[:30]:
        out.append(f"- {lab}: oracle {n}, expected {e} ({how}), oracle stable {st}")
    return out


def member_size_table():
    out = [
        "",
        "#### member_size by member Einstein radius (lost / roots per setting, 10 sources each)",
        "",
        "| member | "
        + " | ".join(NAMES[x] for x in ("tri_prod", "tri_fine", "adapt0", "adapt1", "cert"))
        + " | unstable truth |",
        "|---|---|---|---|---|---|---|",
    ]
    t = tr.load_truth("member_size")
    tab = defaultdict(dict)
    for x in ("tri_prod", "tri_fine", "adapt0", "adapt1", "cert"):
        sc = scores("member_size", x)
        if not sc:
            continue
        for r in sc["problems"]:
            tag = r["label"].split("/")[1]
            lo, ro = tab[tag].get(x, (0, 0))
            tab[tag][x] = (lo + len(r["lost"]), ro + r["roots"])
    for tag in sorted(tab, key=lambda z: (z.startswith("core"), float(z.lstrip("zcore")))):
        uns = sum(
            1 for k, rec in t["problems"].items() if k.split("/")[1] == tag and not rec["stable"]
        )
        out.append(
            f"| {tag} | "
            + " | ".join(
                f"{tab[tag][x][0]}/{tab[tag][x][1]}" if x in tab[tag] else "-"
                for x in ("tri_prod", "tri_fine", "adapt0", "adapt1", "cert")
            )
            + f" | {uns} |"
        )
    return out


def pooled(rows_by_case, solver, cases):
    k = n = 0
    for c in cases:
        r = rows_by_case.get(c, {}).get("rows", {}).get(solver)
        if not r or "not_run" in r or r["refused"]:
            continue
        k += r["lost_in_field"]
        n += r["roots"] - r["roots_outside_field"]
    return k, n


def main():
    rows = {c: load(c) for c in ORDER}
    rows = {c: d for c, d in rows.items() if d}
    L = [
        "# Validation of the frozen Fast and Adaptive settings on unseen sets (2026-11-28)",
        "",
        "Code: `scripts/cases_targeted.py` (sets), `scripts/truth_targeted.py` (oracle, with local fine boxes), "
        "`scripts/run_validation.py` (solvers), `scripts/adjudicate_validation.py` (Part 3), "
        "`scripts/validation_report.py` (this file). Raw: `results/cluster/image_plane/point_solver/validation/<case>.json`, "
        "`results/cluster/image_plane/point_solver/validation/adjudication__<case>.json`, `results/cluster/image_plane/point_solver/scores/<case>__V_<solver>.json`, "
        "truth `results/cluster/image_plane/point_solver/truth/<case>.json`.",
        "",
        "Settings run unchanged: Fast = `run_seed.FINAL['Fast']['galaxy']` (h 0.8\", rule ii, K 20, 10 iterations, "
        "galaxy-scale only); Adaptive = `run_seed.FINAL['Adaptive']` (h 0.8\" galaxy / 2.0\" cluster, rule i + bridged "
        "3x8 rings, K 100, 10 iterations) at lattice offsets (0,0) and (0.31,0.73); triangle = library-equivalent strict "
        'rule, nd1, D0 at 1.0"/0.2" (prod) and 0.25"/0.05" (fine); Certified = `CertConfig(scale 2.0"/0.4", mode full)`. '
        'Roots = oracle roots with accepted = True and |mu| > 0.1; one-to-one matching at 0.01". Evaluations: triangle and '
        "Certified NumPy point evaluations per problem; Fast/Adaptive JAX-equivalent evaluations per source with the seed "
        "table amortised over the sources of each lens model.",
        "",
    ]
    verdict = V / "verdict.md"
    if verdict.exists():
        L += ["## Verdict", "", verdict.read_text().strip(), ""]
    L += ["## Per-set results", ""]
    for c, d in rows.items():
        L += set_table(c, d)
        if c == "member_size":
            L += member_size_table()
            L.append("")
        if c.startswith("open_fold"):
            L += open_fold_analysis(c)
            L.append("")
    # Adaptive failure list
    L += ["## Every Adaptive loss, with cause", ""]
    n_fail = 0
    for c in rows:
        p = V / f"adjudication__{c}.json"
        if not p.exists():
            continue
        a = json.loads(p.read_text())
        for f in a["adaptive_losses"]:
            n_fail += 1
            L.append(
                f"- {c} {NAMES[f['solver']]} `{f['label']}` ({f['position'][0]:.4f}, {f['position'][1]:.4f}), "
                f'mu {f["mu"]:.3g}, {f["dist_nearest_centre"]:.3f}" from a profile centre, other root '
                f'{(f["dist_nearest_other_root"] or float("nan")):.4f}" away: **{f["cause"]}** '
                f"(oracle root confirmed by local search: {f['oracle_root_check']}; diagnose: {f['diagnosis'].get('why')}; "
                f'nearest seed {f["diagnosis"].get("nearest_seed", {}).get("dist", float("nan")):.3f}")'
            )
    if not n_fail:
        L.append("None.")
    L += ["", "## Oracle disagreements (unmatched_real and Certified vs oracle)", ""]
    for c in rows:
        p = V / f"adjudication__{c}.json"
        if not p.exists():
            continue
        a = json.loads(p.read_text())
        for u in a["unmatched_real"]:
            L.append(
                f"- {c} {NAMES[u['solver']]} `{u['label']}` unmatched_real at ({u['position'][0]:.4f}, "
                f"{u['position'][1]:.4f}), residual {u['residual']:.1e}: {u['verdict_full']} "
                f"(local mu {u.get('mu_nearest')})"
            )
        for u in a["certified_disagreements"]:
            L.append(
                f"- {c} Certified missed oracle root `{u['label']}` ({u['position'][0]:.4f}, {u['position'][1]:.4f}) "
                f"mu {u['mu']:.3g}: oracle root {u['oracle_root_check']} by local search; Certified unresolved cells "
                f"{u['cert_unresolved_cells']}, aborted {u['cert_aborted']}"
            )
    # pooled
    unseen = list(rows)
    L += [
        "",
        "## Pooled miss rate over all unseen sets",
        "",
        "One-sided 95% Clopper-Pearson upper bound (= rule of three when k = 0). Images within one problem share a lens "
        "model and a source, and problems within a set share lens models, so the trials are correlated: the bound is an "
        "upper bound on a per-image miss rate only under independence, and the effective sample is smaller than n.",
        "",
        "| solver | sets | lost (in field) | roots (in field) | miss rate | 95% upper bound |",
        "|---|---|---|---|---|---|",
    ]
    for s in ("tri_prod", "tri_fine", "fast", "adapt0", "adapt1", "cert"):
        cs_ = [
            c
            for c in unseen
            if s in rows[c]["rows"]
            and "not_run" not in rows[c]["rows"][s]
            and not rows[c]["rows"][s]["refused"]
        ]
        k, n = pooled(rows, s, cs_)
        if n:
            L.append(
                f"| {NAMES[s]} | {len(cs_)} | {k} | {n} | {k / n:.2e} | {cp_upper(k, n):.2e} |"
            )
    (ct.cs.RESULTS / "validation_summary.md").write_text("\n".join(L) + "\n")
    print("wrote", ct.cs.RESULTS / "validation_summary.md")


if __name__ == "__main__":
    main()
