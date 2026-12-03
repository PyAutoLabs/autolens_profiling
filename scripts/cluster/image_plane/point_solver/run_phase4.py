"""Phase 4 (2026-11-29): NumPy reference, comparisons and tables for the phase-4 configuration.

usage:
  python run_phase4.py numpy <set> --cfg <cfg> [--start i --stop j]
      uncapped NumPy Certified (solve_certified, mode full, 0.001") on the phase-4 sample labels that have no NumPy
      result yet (existing numpy3 / numpy4 files are reused: same NumPy code, same library bf4d9552).
      Sample: existing sets = phase-2 sample + phase-3 sample (numpy3 labels) + every problem <cfg> flags;
      fresh sets (cases_wild.FRESH) = every problem <cfg> flags + a seed-42 random subsample of 150 of the rest.
  python run_phase4.py compare <set> --cfg <cfg>          JAX <cfg> vs NumPy on the sample (silent losses)
  python run_phase4.py fbcompare <set> --cfg <cfg>        +2-level fallback images vs NumPy on the flagged problems
  python run_phase4.py gridcmp --ref <cfg3> --new <cfg4> per-problem differences on the 18 grid sets
  python run_phase4.py tables --cfg <cfg4> --rm <cfg_rm> --ref <cfg3>   results/certified_jax/phase4_tables.md/.json
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import argparse
import glob
import json
import subprocess
import time

import numpy as np

import cases_wild as CW
import run_certified_jax as R
import run_wild as W

OUT = R.OUT
WOUT = W.OUT
UNSEEN = (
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
)
TUNING = ("galaxy", "galaxy_subhalo", "simple", "viz_cluster", "pandora")
WILD = ("wild_galaxy", "wild_cluster", "wild_pandora")
FRESH = tuple(CW.FRESH)
CFG3 = "K128_s0.01_ck_kn32_cc32_sr4_cr256_mf0.1"


def ag_commit():
    return subprocess.run(
        ["git", "-C", __import__("_paths").GALAXY_REPO, "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
    ).stdout.strip()


def grid_file(case, cfg):
    """Phase-3 tuning-set results carry the label _p3e."""
    if cfg == CFG3 and case in TUNING:
        return OUT / f"{case}__JAXB_{cfg}_p3e.json"
    return OUT / f"{case}__JAXB_{cfg}.json"


def numpy_results(name):
    out = {}
    for tag in ("numpy3", "numpy4"):
        for f in sorted(glob.glob(str(WOUT / f"{name}__{tag}__*.json"))):
            out.update(json.loads(open(f).read()))
    return out


def sample4(name, cfg):
    labels = [p.label for p in W.problems(name)]
    fl = {lab for lab, r in W.load_jax(name, cfg).items() if W.flagged(r)}
    if name in FRESH:
        rng = np.random.default_rng(42)
        rest = [l for l in labels if l not in fl]
        extra = rng.choice(len(rest), size=min(150, len(rest)), replace=False)
        base = {rest[i] for i in extra}
    else:
        base = W.phase2_labels(name) | set(numpy_results(name))
    return sorted(base | fl, key=labels.index), fl


def numpy_run(name, cfg, start, stop):
    import bounds as B
    import solver_certified as SC

    sample, fl = sample4(name, cfg)
    have = numpy_results(name)
    todo = [l for l in sample if l not in have][start:stop]
    probs = {p.label: p for p in W.problems(name)}
    scale = W.START[next(iter(probs.values())).meta["scale"]]
    out, lb_cache, t0 = {}, {}, time.time()
    for lab in todo:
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
            "flagged_jax_p4": lab in fl,
        }
    WOUT.mkdir(parents=True, exist_ok=True)
    (WOUT / f"{name}__numpy4__{start}_{stop}.json").write_text(json.dumps(out, default=float))
    msg = (
        f"[{ag_commit()}] wild {name} NumPy uncapped (phase-4 sample {len(sample)}, {len(have)} already solved) "
        f"[{start}:{stop}] of {len([l for l in sample if l not in have])} to do: {len(out)} solved ({time.time() - t0:.0f}s)"
    )
    print(msg, flush=True)
    R.progress(msg)


def _cmp_rows(name, jr, npr, labels):
    probs = {p.label: p for p in W.problems(name)}
    rows = []
    for lab in labels:
        nr, j = npr.get(lab), jr.get(lab)
        if nr is None or j is None:
            rows.append({"label": lab, "missing": True})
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
            if d > W.MATCH:
                lost.append({"position": r["position"], "mu": r["mu"], "dist": float(d)})
        npos = np.asarray([r["position"] for r in nr["roots"]], float).reshape(-1, 2)
        extra = []
        for im in imgs:
            d = np.hypot(*(npos - im).T).min() if len(npos) else np.inf
            if d > W.MATCH:
                extra.append({"position": im.tolist(), "dist": float(d)})
        fl = W.flagged(j)
        rows.append(
            {
                "label": lab,
                "numpy_roots": len(roots),
                "lost": lost,
                "extra_jax": extra,
                "jax_flagged": fl,
                "silent": len(lost) if not fl else 0,
                "numpy_unresolved": nr["n_unresolved"],
                "jax_overflow": j.get("overflow"),
                "jax_unresolved": j.get("n_unresolved"),
            }
        )
    ok = [r for r in rows if not r.get("missing")]
    s = {
        "set": name,
        "problems": len(ok),
        "missing": len(rows) - len(ok),
        "numpy_roots": sum(r["numpy_roots"] for r in ok),
        "lost": sum(len(r["lost"]) for r in ok),
        "silent": sum(r["silent"] for r in ok),
        "lost_in_flagged": sum(len(r["lost"]) for r in ok if r["jax_flagged"]),
        "extra_jax": sum(len(r["extra_jax"]) for r in ok),
        "jax_flagged": sum(r["jax_flagged"] for r in ok),
        "numpy_unresolved_problems": sum(r["numpy_unresolved"] > 0 for r in ok),
        "silent_list": [r for r in ok if r["silent"]],
    }
    return s, rows


def compare(name, cfg):
    sample, fl = sample4(name, cfg)
    s, rows = _cmp_rows(name, W.load_jax(name, cfg), numpy_results(name), sample)
    s.update(cfg=cfg, flagged_in_sample=len(fl), pyautogalaxy=ag_commit())
    (WOUT / f"{name}__compare4__{cfg}.json").write_text(
        json.dumps({"summary": s, "rows": rows}, indent=1, default=float)
    )
    msg = (
        f"[{s['pyautogalaxy']}] wild {name} compare4 {cfg}: {s['problems']} problems ({s['missing']} missing NumPy), NumPy roots "
        f"{s['numpy_roots']}, JAX lost {s['lost']} (SILENT {s['silent']}, in flagged {s['lost_in_flagged']}), extra {s['extra_jax']}, "
        f"JAX-flagged {s['jax_flagged']}, NumPy unresolved>0 {s['numpy_unresolved_problems']}"
    )
    print(msg, flush=True)
    R.progress(msg)


def fbcompare(name, cfg, tag="K256_lev2"):
    d = json.loads((WOUT / f"{name}__fallback__{cfg}__{tag}.json").read_text())
    jr = {
        lab: {
            "images": r["after"]["images"],
            "overflow": r["after"]["overflow"],
            "n_unresolved": r["after"]["n_unresolved"],
            "refused": False,
        }
        for lab, r in d["rows"].items()
    }
    s, rows = _cmp_rows(name, jr, numpy_results(name), list(jr))
    s.update(cfg=cfg, cleared=d["cleared"], flagged=d["flagged"], pyautogalaxy=ag_commit())
    (WOUT / f"{name}__fbcompare4__{cfg}.json").write_text(
        json.dumps({"summary": s, "rows": rows}, indent=1, default=float)
    )
    msg = (
        f"[{s['pyautogalaxy']}] wild {name} fallback (+2 levels) of {cfg} vs NumPy: {s['problems']}/{d['flagged']} compared "
        f"({s['missing']} missing), cleared {d['cleared']}, lost {s['lost']} (SILENT after fallback {s['silent']}), extra {s['extra_jax']}"
    )
    print(msg, flush=True)
    R.progress(msg)


def gridcmp(ref, new, tol=0.01):
    """Per problem: images one-to-one at tol (0.01"), flags (overflow kinds, unresolved) and every change."""
    import compare_configs as CC

    out = {"ref": ref, "new": new, "tol": tol, "sets": {}}
    for case in TUNING + UNSEEN:
        fa, fb = grid_file(case, ref), grid_file(case, new)
        if not (fa.exists() and fb.exists()):
            out["sets"][case] = {"missing": [str(f.name) for f in (fa, fb) if not f.exists()]}
            continue
        A = {r["label"]: r for r in json.loads(fa.read_text())["problems"]}
        Bn = {r["label"]: r for r in json.loads(fb.read_text())["problems"]}
        ch, img_diff, max_shift = [], [], 0.0
        for lab, a in A.items():
            b = Bn[lab]
            if a["refused"]:
                continue
            if not CC.same_images(a["images"], b["images"], tol):
                img_diff.append(lab)
            elif len(a["images"]):
                ia, ib = (
                    np.asarray(a["images"]).reshape(-1, 2),
                    np.asarray(b["images"]).reshape(-1, 2),
                )
                max_shift = max(
                    max_shift,
                    float(np.hypot(*(ia[:, None] - ib[None]).transpose(2, 0, 1)).min(1).max()),
                )
            fa_, fb_ = bool(a["flagged"]), bool(b["flagged"])
            kinds = {
                k: (a.get(k), b.get(k))
                for k in ("search_overflow", "newton_overflow", "cut_overflow")
                if bool(a.get(k)) != bool(b.get(k))
            }
            if fa_ != fb_ or kinds or (a["n_unresolved"] or 0) != (b["n_unresolved"] or 0):
                ch.append(
                    {
                        "label": lab,
                        "flagged": [fa_, fb_],
                        "n_unresolved": [a["n_unresolved"], b["n_unresolved"]],
                        "overflow": [a["overflow"], b["overflow"]],
                        "kinds": kinds,
                        "direction": "cleared"
                        if fa_ and not fb_
                        else ("raised" if fb_ and not fa_ else "count/kind only"),
                    }
                )
        out["sets"][case] = {
            "image_mismatch": img_diff,
            "max_image_shift": max_shift,
            "changes": ch,
        }
    (OUT / f"phase4_gridcmp__{new}.json").write_text(json.dumps(out, indent=1, default=float))
    tot_i = sum(len(v.get("image_mismatch", [])) for v in out["sets"].values())
    tot_c = [c for v in out["sets"].values() for c in v.get("changes", [])]
    msg = (
        f'grid per-problem {ref} -> {new}: image mismatches (0.01") {tot_i}; flag changes {len(tot_c)} (cleared '
        f"{sum(c['direction'] == 'cleared' for c in tot_c)}, raised {sum(c['direction'] == 'raised' for c in tot_c)}, count/kind only "
        f"{sum(c['direction'] == 'count/kind only' for c in tot_c)}); max image shift "
        f'{max([v.get("max_image_shift", 0) for v in out["sets"].values()]):.1e}"; missing '
        f"{[k for k, v in out['sets'].items() if 'missing' in v]}"
    )
    print(msg, flush=True)
    R.progress(msg)
    return out


def _j(path):
    return json.loads(path.read_text()) if path.exists() else None


def tables(cfg, rm, ref):
    L, js = (
        [],
        {
            "cfg": cfg,
            "rm": rm,
            "ref": ref,
            "grid": {},
            "wild": {},
            "fallback_grid": {},
            "fallback_wild": {},
        },
    )
    L.append(
        f"# Phase 4 tables (2026-11-29)\n\nConfiguration under test: `{cfg}` (= phase-3 frozen `{ref}` with 64 ellipsoid "
        f"slots and the centre workarounds removed). `{rm}` = phase-3 setting with the removals only (32 slots). "
        f"PyAutoGalaxy bf4d9552 for every row. Generated by `scripts/run_phase4.py tables`.\n"
    )
    L.append("## Grid: 18 sets, configuration under test\n")
    L.append(
        "| set | role | accepted | roots | lost in field | SILENT | spurious | dup. | overflow: search / Newton / cut | "
        "unresolved | proven-faint problems | flagged | peak kept | phase 3 flagged | removals only (cc32) flagged |"
    )
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    tot = {
        k: 0
        for k in (
            "acc",
            "roots",
            "lost",
            "sil",
            "sp",
            "du",
            "so",
            "no",
            "co",
            "un",
            "fa",
            "fl",
            "fl3",
            "flrm",
        )
    }
    for case in TUNING + UNSEEN:
        d, d3, drm = _j(grid_file(case, cfg)), _j(grid_file(case, ref)), _j(grid_file(case, rm))
        if d is None:
            L.append(f"| {case} | missing |" + " |" * 13)
            continue
        s, rows = d["summary"], d["problems"]
        acc = [r for r in rows if not r["refused"]]
        row = dict(
            acc=len(acc),
            roots=s["roots_accepted_problems"],
            lost=s["lost_in_field"],
            sil=s["silent_losses"],
            sp=s["spurious"],
            du=s["duplicates"],
            so=sum(bool(r.get("search_overflow")) for r in acc),
            no=sum(bool(r.get("newton_overflow")) for r in acc),
            co=sum(bool(r.get("cut_overflow")) for r in acc),
            un=s["unresolved_problems"],
            fa=s.get("faint_problems", 0),
            fl=s["flagged_problems"],
            fl3=d3["summary"]["flagged_problems"] if d3 else 0,
            flrm=drm["summary"]["flagged_problems"] if drm else 0,
        )
        for k in tot:
            tot[k] += row[k]
        js["grid"][case] = {
            **row,
            "peak": s["peak_pass_max"],
            "lost_outside": s["lost_outside_field"],
            "refused": s["refused"],
        }
        extra = (
            f" ({s['lost_outside_field']} outside field)" if s["lost_outside_field"] else ""
        ) + (f" ({s['refused']} refused)" if s["refused"] else "")
        L.append(
            f"| {case} | {'tuning' if case in TUNING else 'unseen'} | {row['acc']} | {row['roots']} | {row['lost']}{extra} | "
            f"**{row['sil']}** | {row['sp']} | {row['du']} | {row['so']} / {row['no']} / {row['co']} | {row['un']} | {row['fa']} | "
            f"{row['fl']} | {s['peak_pass_max']} | {row['fl3']} | {row['flrm']} |"
        )
    pc = lambda v: f"{100 * v / max(tot['acc'], 1):.1f} %"
    L.append(
        f"| **total** | | {tot['acc']} | {tot['roots']} | {tot['lost']} | **{tot['sil']}** | {tot['sp']} | {tot['du']} | "
        f"{tot['so']} / {tot['no']} / {tot['co']} | {tot['un']} | {tot['fa']} | {tot['fl']} ({pc(tot['fl'])}) | | "
        f"{tot['fl3']} ({pc(tot['fl3'])}) | {tot['flrm']} ({pc(tot['flrm'])}) |\n"
    )
    js["grid_total"] = tot
    g = _j(OUT / f"phase4_gridcmp__{cfg}.json")
    if g:
        L.append(
            f'### Per-problem differences, phase-3 frozen `{ref}` -> `{cfg}` (images one-to-one at 0.01")\n'
        )
        L.append('| set | image mismatches | max image shift (") | flag changes |')
        L.append("|---|---|---|---|")
        for case, v in g["sets"].items():
            chs = "; ".join(
                f"{c['label'].split('/', 1)[-1]}: {c['direction']} (unres {c['n_unresolved'][0]} -> {c['n_unresolved'][1]}, "
                f"overflow {c['overflow'][0]} -> {c['overflow'][1]}{', ' + str(c['kinds']) if c['kinds'] else ''})"
                for c in v.get("changes", [])
            )
            L.append(
                f"| {case} | {len(v.get('image_mismatch', [])) if 'missing' not in v else 'missing'} | "
                f"{v.get('max_image_shift', 0):.1e} | {chs or '-'} |"
            )
        js["gridcmp"] = g
        L.append("")
    grm = _j(OUT / f"phase4_gridcmp__{rm}.json")
    if grm:
        L.append(f"### Per-problem differences, `{ref}` -> `{rm}` (removals only)\n")
        L.append('| set | image mismatches | max image shift (") | flag changes |')
        L.append("|---|---|---|---|")
        for case, v in grm["sets"].items():
            chs = "; ".join(
                f"{c['label'].split('/', 1)[-1]}: {c['direction']} (unres {c['n_unresolved'][0]} -> {c['n_unresolved'][1]})"
                for c in v.get("changes", [])
            )
            L.append(
                f"| {case} | {len(v.get('image_mismatch', [])) if 'missing' not in v else 'missing'} | "
                f"{v.get('max_image_shift', 0):.1e} | {chs or '-'} |"
            )
        L.append("")
    L.append("## Wild prior draws (no truth; uncapped NumPy Certified on the phase-4 sample)\n")
    L.append(
        "| set | fresh | problems | overflow: search / Newton / cut | unresolved | proven-faint problems | flagged | "
        "peak kept med / p95 / max | NumPy-compared | NumPy roots | lost | SILENT | extra | NumPy unresolved | flagged phase 3 | flagged removals-only |"
    )
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name in WILD + FRESH:
        rows = W.load_jax(name, cfg)
        if not rows:
            continue
        acc = [r for r in rows.values() if not r["refused"]]
        so = sum(bool(r.get("search_overflow")) for r in acc)
        no = sum(bool(r.get("newton_overflow")) for r in acc)
        co = sum(bool(r.get("cut_overflow")) for r in acc)
        un = sum(r["n_unresolved"] > 0 for r in acc)
        fa = sum((r.get("n_faint") or 0) > 0 for r in acc)
        fl = sum(W.flagged(r) for r in acc)
        pk = np.array([r["n_pass_max"] for r in acc])
        c = _j(WOUT / f"{name}__compare4__{cfg}.json")
        cs_ = c["summary"] if c else {}
        r3 = W.load_jax(name, ref)
        rr = W.load_jax(name, rm)
        f3 = sum(W.flagged(r) for r in r3.values()) if r3 else None
        frm = sum(W.flagged(r) for r in rr.values()) if rr else None
        js["wild"][name] = dict(
            problems=len(rows),
            search_overflow=so,
            newton_overflow=no,
            cut_overflow=co,
            unresolved=un,
            faint=fa,
            flagged=fl,
            compare={k: v for k, v in cs_.items() if k != "silent_list"},
            flagged_p3=f3,
            flagged_rm=frm,
        )
        L.append(
            f"| {name} | {'yes' if name in FRESH else 'no'} | {len(rows)} | {so} / {no} / {co} | {un} | {fa} | {fl} "
            f"({100 * fl / len(acc):.1f} %) | {np.median(pk):.0f} / {np.percentile(pk, 95):.0f} / {pk.max()} | {cs_.get('problems')} | "
            f"{cs_.get('numpy_roots')} | {cs_.get('lost')} | **{cs_.get('silent')}** | {cs_.get('extra_jax')} | "
            f"{cs_.get('numpy_unresolved_problems')} | {f3 if f3 is not None else '-'} | {frm if frm is not None else '-'} |"
        )
    L.append(
        '\n## Fallback: +2 refinement levels (K 256, s_stop 0.0025", Newton 64, other options unchanged)\n'
    )
    L.append(
        "| set | flagged | clear after | lost after (vs truth / NumPy) | silent after | extra |"
    )
    L.append("|---|---|---|---|---|---|")
    for case in TUNING + UNSEEN:
        d = _j(OUT / f"{case}__fallback3__{cfg}.json")
        if d is None:
            continue
        js["fallback_grid"][case] = {
            k: d[k] for k in ("flagged", "cleared", "lost_in_field_after", "silent_after")
        }
        sp = sum(r["spurious"] for r in d["rows"])
        L.append(
            f"| {case} | {d['flagged']} | {d['cleared']} | {d['lost_in_field_after']} | {d['silent_after']} | {sp} |"
        )
    for name in WILD + FRESH:
        d = _j(WOUT / f"{name}__fallback__{cfg}__K256_lev2.json")
        fc = _j(WOUT / f"{name}__fbcompare4__{cfg}.json")
        if d is None:
            continue
        fs = fc["summary"] if fc else {}
        js["fallback_wild"][name] = {
            "flagged": d["flagged"],
            "cleared": d["cleared"],
            "compare": {k: v for k, v in fs.items() if k != "silent_list"},
        }
        L.append(
            f"| {name} | {d['flagged']} | {d['cleared']} | {fs.get('lost')} of {fs.get('numpy_roots')} NumPy roots "
            f"({fs.get('problems')} compared) | {fs.get('silent')} | {fs.get('extra_jax')} |"
        )
    (OUT / "phase4_tables.md").write_text("\n".join(L) + "\n")
    (OUT / "phase4_tables.json").write_text(json.dumps(js, indent=1, default=float))
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what")
    ap.add_argument("set", nargs="?")
    ap.add_argument("--cfg")
    ap.add_argument("--rm")
    ap.add_argument("--ref", default=CFG3)
    ap.add_argument("--new")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=None)
    a = ap.parse_args()
    if a.what == "numpy":
        numpy_run(a.set, a.cfg, a.start, a.stop)
    elif a.what == "compare":
        compare(a.set, a.cfg)
    elif a.what == "fbcompare":
        fbcompare(a.set, a.cfg)
    elif a.what == "gridcmp":
        gridcmp(a.ref, a.new)
    elif a.what == "tables":
        tables(a.cfg, a.rm, a.ref)
    else:
        raise SystemExit(a.what)


if __name__ == "__main__":
    main()
