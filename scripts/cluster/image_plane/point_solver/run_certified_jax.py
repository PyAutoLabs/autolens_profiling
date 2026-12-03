"""Correctness and static cost of the JAX Certified prototype (solver_certified_jax.py).

usage:
  python run_certified_jax.py sweep <case> [--configs K512_s0.1,K512_s0.03,...] [--backend B]
  python run_certified_jax.py kept <case> [--n 4]            kept-set equality vs the NumPy search (bounds.py bounds)
  python run_certified_jax.py inflation <case> [--n 8]       kept-count inflation, JAX bounds vs bounds.py bounds
  python run_certified_jax.py backend_a <case> [--n 4]       backend A vs backend B images on a sample
  python run_certified_jax.py static                          static cost table (K 128 / 512, S 1 / 8 / 64)
  python run_certified_jax.py grad                            jax.grad of an image position vs finite difference
  python run_certified_jax.py report                          collect results/certified_jax/*.json into tables

Sets: the five tuning cases (cases.get_problems with DEFAULT_COUNTS, start scale 0.4" galaxy-scale,
2.0" clusters, as run_validation's Certified) and every unseen set of cases_targeted.py (problems with
oracle truth, run_validation.load_problems). Refusals (two lens planes, families without a bound) are
recorded, never worked around.

Scoring: score_generic.score_problem (one-to-one matching at 0.01", oracle roots with |mu| > 0.1).
A loss is SILENT when the problem raised no flag (no overflow, n_unresolved == 0, not refused) and
the lost root lies inside the field (roots outside the field are outside every solver's contract and
are counted separately).

Outputs: results/certified_jax/<case>__<config>.json (per problem) and appends to
results/_progress_certified_jax.md.
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import argparse
import json
import math
import sys
import time
from collections import OrderedDict

import numpy as np

import solver_certified_jax as SJ
import jax
import jax.numpy as jnp

import bounds as B
import cases as cs
import score_generic as sg
import truth as tr

OUT = cs.RESULTS / "certified_jax"
PROGRESS = cs.RESULTS / "_progress_certified_jax.md"
TUNING = ("galaxy", "galaxy_subhalo", "simple", "viz_cluster", "pandora")
START = {"galaxy": 0.4, "cluster": 2.0}
S_PAD = (1, 2, 4, 8, 16, 32, 64)


def progress(msg):
    with open(PROGRESS, "a") as fh:
        fh.write(f"- {time.strftime('%H:%M')} {msg}\n")


def parse_config(name):
    """'K512_s0.001[_ck|_cf][_kn64][_nb][_ccC][_cnX][_srM][_mfU]' -> (K, s_stop, options): ck = cut test in the keep
    rule, cf = in the finish only, knN = Newton on N slots, nb = no ball test (pre-fix finish; timing comparison
    only). Phase 3: ccC = compacted cut test on C slots, cnX = candidate radius R + X s (default 4), srM =
    hierarchical SIE curve test refining M blocks, mfU = proven-faint class with mu_min = U.
    Phase 4: wa = centre workarounds for the old library ON (reproduces phase 3; default off). Unknown tokens
    (e.g. labels p3e, p4) are ignored."""
    tok = name.split("_")
    opts = {"cut_keep": "ck" in tok, "cut_finish": "cf" in tok, "K_newton": None}
    if "nb" in tok:
        opts["ball_test"] = False
    if "wa" in tok:  # phase 4: the old-library centre workarounds (phase-3 behaviour)
        opts["centre_workarounds"] = True
    if "ol" in tok:  # phase 5 (2026-11-30): the old (phase-4) lattice and finish, bit for bit
        opts["phase5"] = False
    # phase 6 (2026-11-30): fk = proven-faint discard in the keep rule, fc = core faint class, kc = cored radial cut,
    # fsN = slots for those tests per level (default 4K). None of them present = phase-5 behaviour.
    if "fk" in tok:
        opts["faint_keep"] = True
    if "fc" in tok:
        opts["faint_core"] = True
    if "kc" in tok:
        opts["core_cut"] = True
    if "pc" in tok:
        opts["pair_c0"] = True
    if "mc" in tok:
        opts["member_cut_cored"] = True
    if "co" in tok:  # phase 6b: cut-slot overflow is reported but does not flag
        opts["cut_overflow_flags"] = False
    for t in tok[2:]:
        if t.startswith("kn"):
            opts["K_newton"] = int(t[2:])
        elif t.startswith("cc"):  # phase 3: compacted cut test, C slots
            opts["cut_C"] = int(t[2:])
        elif t.startswith("cr"):  # phase 3: slots for the radial cut tests (default K)
            opts["cut_Cr"] = int(t[2:])
        elif t.startswith("cn"):  # phase 3: candidate radius R + cn * s
            opts["cut_near"] = float(t[2:])
        elif t.startswith("sr"):  # phase 3: hierarchical SIE curve test, m refined blocks
            opts["sie_refine"] = int(t[2:])
        elif t.startswith("mf"):  # phase 3: proven-faint class at mu_min = value
            opts["mu_faint"] = float(t[2:])
            opts["faint_test"] = True
        elif t.startswith("fs") and t[2:].isdigit():  # phase 6: faint / core-cut slots per level
            opts["faint_C"] = int(t[2:])
        elif (
            t.startswith("rp") and "-" in t
        ):  # phase 7: polar Newton repair rpU-R-P-N (solver docstring)
            opts["repair_polar"] = tuple(int(v) for v in t[2:].split("-"))
    return int(tok[0][1:]), float(tok[1][1:]), opts


def load_set(case):
    if case in TUNING:
        probs = cs.get_problems(case, n=cs.DEFAULT_COUNTS[case])
        truth = tr.load_truth(case)
        probs = tr.freeze_sources(
            case, probs, truth
        )  # phase 3: truth betas; a different set raises
        scale = "galaxy" if case.startswith("galaxy") else "cluster"
        for p in probs:
            p.meta.setdefault("scale", scale)
    else:
        import run_validation as rv

        probs, truth = rv.load_problems(case)
    return probs, truth


def outside_field(pos, field_):
    half = 0.5 * field_["size"]
    return bool(np.abs(np.asarray(pos, float) - np.asarray(field_["origin"], float)).max() > half)


def group_by_model(probs):
    groups = OrderedDict()
    for p in probs:
        groups.setdefault(id(p.lensmap.raw_tracer), []).append(p)
    return list(groups.values())


_RATIO: dict = {}


def ratio_of(lm):
    key = (id(lm.raw_tracer), lm.source_redshift)
    if key not in _RATIO:
        r, ok, _ = B.distance_ratio(lm, B.mass_profiles(lm))
        _RATIO[key] = (float(r), bool(ok))
    return _RATIO[key]


def run_solver(cj, probs):
    """Solve every problem with CertifiedJax cj (vmap over each model's sources). Returns {label: out}."""
    res = {}
    t_compile = {}
    for grp in group_by_model(probs):
        model, info = cj.model_from_lensmap(grp[0].lensmap)
        if model is None:
            for p in grp:
                res[p.label] = {
                    "refused": True,
                    "info": {k: v for k, v in info.items() if k != "structure"},
                    "images": np.zeros((0, 2)),
                }
            continue
        ratios = [ratio_of(p.lensmap) for p in grp]
        if not all(ok for _, ok in ratios):
            for p in grp:
                res[p.label] = {
                    "refused": True,
                    "info": {"ratio_inconsistent": True},
                    "images": np.zeros((0, 2)),
                }
            continue
        for i0 in range(0, len(grp), 64):
            chunk = grp[i0 : i0 + 64]
            S = len(chunk)
            Sp = next(v for v in S_PAD if v >= S)
            betas = np.array([p.beta for p in chunk] + [chunk[0].beta] * (Sp - S), float)
            rr = np.array([r for r, _ in ratios[i0 : i0 + S]] + [ratios[i0][0]] * (Sp - S), float)
            src = {"beta": jnp.asarray(betas), "ratio": jnp.asarray(rr)}
            key = (cj.ref_of(info), Sp, json.dumps(info["structure"]["counts"]))
            t0 = time.perf_counter()
            out = cj.solve(model, src, info)
            out = jax.tree_util.tree_map(np.asarray, out)
            dt = time.perf_counter() - t0
            if key not in t_compile:
                t_compile[key] = dt
            for j, p in enumerate(chunk):
                o = {k: v[j] for k, v in out.items()}
                imgs = o["images"][o["image_valid"]]
                # phase 5: the traced parameter-domain predicate (review finding 2) refuses inside the jitted solve
                res[p.label] = {
                    "refused": bool(o.get("refused", False)),
                    "domain_refused": bool(o.get("refused", False)),
                    "images": imgs,
                    "overflow": bool(o["overflow"]),
                    "n_unresolved": int(o["n_unresolved"]),
                    "n_unresolved_singular": int(o["n_unresolved_singular"]),
                    "unresolved_centroids": o["newton_V"][o["unresolved_mask"]].mean(1).tolist(),
                    "newton_overflow": bool(o["newton_overflow"]),
                    "search_overflow": bool(o["search_overflow"]),
                    "n_need_newton": int(o["n_need_newton"]),
                    "n_cut_final": int(o["n_cut_final"]),
                    "n_cut_levels": o["n_cut_levels"].tolist(),
                    "mu_roots": o["mu"][o["root_valid"]].tolist(),
                    "roots_all": o["images"][o["image_valid"]].tolist(),
                    "n_kept_final": int(o["n_kept_final"]),
                    "n_pass_max": int(o["n_pass_max"]),
                    "n_pass_levels": o["n_pass_levels"].tolist(),
                    "n_overflow_levels": int(o["n_overflow_levels"]),
                    "n_roots": int(o["n_roots"]),
                    "parity_sum": int(o["parity_sum"]),
                    "final_V": o["final_V"],
                    "final_valid": o["final_valid"],
                    "cut_overflow": bool(o.get("cut_overflow", False)),
                    "n_cut_cand_max": int(o.get("n_cut_cand_max", 0)),
                    "n_faint": int(o.get("n_faint", 0)),
                    "n_unresolved_raw": int(o.get("n_unresolved_raw", o["n_unresolved"])),
                    "info": {"n_profiles": info["n_profiles"]},
                }
                if "image_certified" in o:  # phase 7: per-image certified mask
                    res[p.label]["images_certified"] = o["image_certified"][o["image_valid"]]
                    res[p.label]["n_repair_images"] = int(o.get("n_repair_images", 0))
                    res[p.label]["slots_K"] = int(o.get("slots_K", cj.K))
                if "n_faint_keep_levels" in o:  # phase 6
                    res[p.label]["n_faint_keep_levels"] = o["n_faint_keep_levels"].tolist()
                    res[p.label]["n_core_cut_levels"] = o["n_core_cut_levels"].tolist()
    return res, t_compile


def score(case, probs, truth, res, label):
    rows = []
    centres = {}
    for p in probs:
        key = id(p.lensmap.raw_tracer), p.lensmap.source_redshift
        if key not in centres:
            centres[key] = p.lensmap.profile_centres()
        o = res[p.label]

        def fn(_p, o=o):
            return {
                "images": o["images"],
                "parity_sum": None if o["refused"] else o["parity_sum"],
                "stats": {},
                "flags": None,
            }

        r = sg.score_problem(p, fn, truth["problems"][p.truth_key], centres[key])
        for l in r["lost"]:
            l["outside_field"] = outside_field(l["position"], p.field)
        flagged = o["refused"] or o.get("overflow", False) or o.get("n_unresolved", 0) > 0
        n_other = (o.get("n_unresolved", 0) or 0) - (o.get("n_unresolved_singular", 0) or 0)
        flagged_strict = o["refused"] or o.get("overflow", False) or n_other > 0
        lost_in = [l for l in r["lost"] if not l["outside_field"]]
        trec = truth["problems"][p.truth_key]  # phase 5 (review finding 6): in-field truth roots
        n_out = sum(
            1
            for q in trec["roots"]
            if q["accepted"]
            and abs(q["magnification"]) > sg.MU_THR
            and outside_field(q["position"], p.field)
        )
        rows.append(
            {
                "label": p.label,
                "roots": r["roots"],
                "roots_in_field": r["roots"] - n_out,
                "found_in_field": r["roots"] - n_out - len(lost_in),
                "found": r["found"],
                "lost": len(r["lost"]),
                "lost_in_field": len(lost_in),
                "lost_list": r["lost"],
                "spurious": r["spurious"],
                "spurious_list": r["spurious_list"],
                "duplicates": r["duplicates"],
                "unmatched_real": r["unmatched_real"],
                "near_oracle_other": r["near_oracle_other"],
                "refused": o["refused"],
                "overflow": o.get("overflow"),
                "n_unresolved": o.get("n_unresolved"),
                "n_kept_final": o.get("n_kept_final"),
                "n_pass_max": o.get("n_pass_max"),
                "n_pass_levels": o.get("n_pass_levels"),
                "parity_sum": r["parity_sum"],
                "parity_sum_expected": r["parity_sum_expected"],
                "n_unresolved_singular": o.get("n_unresolved_singular"),
                "newton_overflow": o.get("newton_overflow"),
                "n_need_newton": o.get("n_need_newton"),
                "search_overflow": o.get("search_overflow"),
                "n_cut_final": o.get("n_cut_final"),
                "n_cut_levels": o.get("n_cut_levels"),
                "cut_overflow": o.get("cut_overflow"),
                "n_cut_cand_max": o.get("n_cut_cand_max"),
                "n_faint": o.get("n_faint"),
                "n_unresolved_raw": o.get("n_unresolved_raw"),
                "images": (np.asarray(o["images"]).tolist() if not o["refused"] else []),
                "unresolved_centroids": o.get("unresolved_centroids"),
                "silent_loss": int(len(lost_in) if not flagged else 0),
                "flagged": bool(flagged),
                "silent_loss_strict": int(len(lost_in) if not flagged_strict else 0),
                "flagged_strict": bool(flagged_strict),
            }
        )
    acc = [p for p, r in zip(probs, rows) if not r["refused"]]
    s = {
        "case": case,
        "config": label,
        "problems": len(rows),
        "refused": sum(r["refused"] for r in rows),
        "roots": sum(r["roots"] for r in rows),
        "roots_accepted_problems": sum(r["roots"] for r in rows if not r["refused"]),
        "roots_in_field_accepted_problems": sum(
            r["roots_in_field"] for r in rows if not r["refused"]
        ),
        "domain_refused_problems": sum(bool(res[r["label"]].get("domain_refused")) for r in rows),
        "lost": sum(r["lost"] for r in rows if not r["refused"]),
        "lost_in_field": sum(r["lost_in_field"] for r in rows if not r["refused"]),
        "lost_outside_field": sum(r["lost"] - r["lost_in_field"] for r in rows if not r["refused"]),
        "spurious": sum(r["spurious"] for r in rows),
        "duplicates": sum(r["duplicates"] for r in rows),
        "unmatched_real": sum(r["unmatched_real"] for r in rows),
        "overflow_problems": sum(bool(r["overflow"]) for r in rows),
        "unresolved_problems": sum((r["n_unresolved"] or 0) > 0 for r in rows),
        "flagged_problems": sum(r["flagged"] and not r["refused"] for r in rows),
        "silent_losses": sum(r["silent_loss"] for r in rows),
        "unresolved_nonsingular_problems": sum(
            ((r["n_unresolved"] or 0) - (r["n_unresolved_singular"] or 0)) > 0 for r in rows
        ),
        "silent_losses_strict": sum(r["silent_loss_strict"] for r in rows),
        "lost_in_flagged_problems": sum(
            r["lost_in_field"] for r in rows if r["flagged"] and not r["refused"]
        ),
        "parity_mismatch": sum(
            1
            for r in rows
            if (not r["refused"])
            and r["parity_sum"] is not None
            and r["parity_sum"] != r["parity_sum_expected"]
        ),
        "peak_pass_max": max([r["n_pass_max"] or 0 for r in rows] or [0]),
        "median_peak_pass": float(
            np.median([r["n_pass_max"] for r in rows if not r["refused"]] or [0])
        ),
        "median_kept_plateau": float(
            np.median(
                [
                    np.median(r["n_pass_levels"][2:] or r["n_pass_levels"])
                    for r in rows
                    if not r["refused"]
                ]
                or [0]
            )
        ),
        "max_need_newton": max([r["n_need_newton"] or 0 for r in rows] or [0]),
        "newton_overflow_problems": sum(bool(r["newton_overflow"]) for r in rows),
        "unresolved_list": [
            {
                "label": r["label"],
                "n_unresolved": r["n_unresolved"],
                "centroids": r["unresolved_centroids"],
                "lost": r["lost_in_field"],
            }
            for r in rows
            if (r["n_unresolved"] or 0) > 0
        ][:300],
        "n_accepted_problems": len(acc),
        "cut_overflow_problems": sum(bool(r.get("cut_overflow")) for r in rows),
        "faint_problems": sum((r.get("n_faint") or 0) > 0 for r in rows),
        "unresolved_raw_problems": sum((r.get("n_unresolved_raw") or 0) > 0 for r in rows),
        "max_cut_candidates": max([r.get("n_cut_cand_max") or 0 for r in rows] or [0]),
    }
    return s, rows


def sweep(case, configs, backend="B", n_newton=12):
    probs, truth = load_set(case)
    scale = START[probs[0].meta["scale"]]
    fields = {json.dumps(p.field, sort_keys=True) for p in probs}
    assert len(fields) == 1, fields
    OUT.mkdir(parents=True, exist_ok=True)
    tables = SJ.build_tables()
    summ = []
    for cfg in configs:
        K, s_stop, opts = parse_config(cfg)
        label = f"JAX{backend}_{cfg}"
        cj = SJ.CertifiedJax(
            probs[0].field,
            scale,
            s_stop=s_stop,
            K=K,
            backend=backend,
            n_newton=n_newton,
            tables=tables,
            **opts,
        )
        t0 = time.perf_counter()
        res, tc = run_solver(cj, probs)
        wall = time.perf_counter() - t0
        s, rows = score(case, probs, truth, res, label)
        st = cj.static_cost(
            probs[0]
            and res
            and next((o["info"]["n_profiles"] for o in res.values() if not o["refused"]), 0)
        )
        s.update(
            static_cost=st,
            options=opts,
            scale=scale,
            K=K,
            s_stop=s_stop,
            backend=backend,
            wall_s=wall,
            n_compiles=len(tc),
            first_call_s=list(tc.values()),
            load_avg=_load(),
        )
        (OUT / f"{case}__{label}.json").write_text(
            json.dumps({"summary": s, "problems": rows}, indent=1, default=float)
        )
        msg = (
            f"{case} {label}: lost {s['lost']}/{s['roots_accepted_problems']} (in field {s['lost_in_field']}, silent "
            f"{s['silent_losses']}), spur {s['spurious']} dup {s['duplicates']} overflow {s['overflow_problems']} "
            f"unres {s['unresolved_problems']} (non-singular {s['unresolved_nonsingular_problems']}, strict-silent {s['silent_losses_strict']})/{s['n_accepted_problems']} refused {s['refused']} peak_pass {s['peak_pass_max']} "
            f"({wall:.0f}s, load {s['load_avg']:.0f})"
        )
        print(msg, flush=True)
        progress("sweep " + msg)
        summ.append(s)
    return summ


def _load():
    import os

    return os.getloadavg()[0]


# ----------------------------------------------------------------------------- kept-set equality
def numpy_levels(p, scale, s_stop):
    """The NumPy Certified search (solver_certified.solve_certified's loop, offset 0) recording each level's kept set."""
    import solver_certified as SC

    lm = p.lensmap
    cfg = SC.CertConfig(scale=scale, precision=s_stop)
    lb = B.lens_bounds(lm)
    half = (
        float(p.field["size"]) / 2
        + abs(float(p.field["origin"][0]))
        + abs(float(p.field["origin"][1]))
        + 2 * cfg.scale
    )
    lbs = SC.LensBoundSet(lb, half)
    lib, tris = SC._initial(p.field, cfg)
    n_levels = int(math.ceil(math.log2(cfg.scale / cfg.precision))) + 1
    out = []
    for level in range(n_levels):
        if len(tris) == 0:
            out.append(np.zeros((0, 2)))
            continue
        plane = lib._plane_triangles(
            tracer=lm.tracer, triangles=tris, xp=np, plane_redshift=lm.source_redshift
        )
        pv = np.asarray(plane.vertices)
        pv, _ = SC.repair_trace(lm, lbs, np.asarray(tris.vertices), pv)
        T = pv[np.asarray(plane.indices)]
        V = np.asarray(tris.triangles)
        eps = lbs.eps_triangles(V, mode="full")
        keep, _ = SC._keep(T, p.beta, eps)
        idx = np.nonzero(keep)[0]
        out.append(V[idx].mean(1))
        tris = tris.for_indexes(indexes=idx).up_sample()
    return out


def _set_diff(a, b, tol):
    if not len(a):
        return 0
    if not len(b):
        return len(a)
    from scipy.spatial import cKDTree

    d, _ = cKDTree(b).query(a)
    return int(np.sum(d > tol))


def kept(case, n=4, s_stop=0.001, K=4096):
    probs, truth = load_set(case)
    scale = START[probs[0].meta["scale"]]
    rng = np.random.default_rng(5)
    pick = sorted(rng.choice(len(probs), size=min(n, len(probs)), replace=False).tolist())
    sample = [probs[i] for i in pick]
    tables = SJ.build_tables()
    rows = []
    for mode in ("np", "jax"):
        cj = SJ.CertifiedJax(
            sample[0].field,
            scale,
            s_stop=s_stop,
            K=K,
            backend="B",
            bound_mode=mode,
            tables=tables,
            record_levels=True,
        )
        for p in sample:
            model, info = cj.model_from_lensmap(p.lensmap)
            if model is None:
                rows.append({"label": p.label, "mode": mode, "refused": True})
                continue
            r, _ = ratio_of(p.lensmap)
            out = cj.solve(
                model, {"beta": jnp.asarray(p.beta[None]), "ratio": jnp.asarray([r])}, info
            )
            out = jax.tree_util.tree_map(lambda a: np.asarray(a)[0], out)
            jl = [c[v] for c, v in zip(out["level_centroids"], out["level_valid"])]
            row = {
                "label": p.label,
                "mode": mode,
                "overflow": bool(out["overflow"]),
                "jax_kept": [int(v) for v in out["n_pass_levels"]],
            }
            if mode == "np":
                nl = numpy_levels(p, scale, s_stop)
                tol = 1e-9 * scale
                row["numpy_kept"] = [len(c) for c in nl]
                row["numpy_not_in_jax"] = [_set_diff(a, b, tol) for a, b in zip(nl, jl)]
                row["jax_not_in_numpy"] = [_set_diff(b, a, tol) for a, b in zip(nl, jl)]
                row["equal_all_levels"] = bool(
                    all(x == 0 for x in row["numpy_not_in_jax"] + row["jax_not_in_numpy"])
                )
            rows.append(row)
            print(json.dumps({k: v for k, v in row.items()}), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"kept__{case}.json").write_text(
        json.dumps({"case": case, "s_stop": s_stop, "K": K, "rows": rows}, indent=1)
    )
    eq = [r.get("equal_all_levels") for r in rows if r["mode"] == "np" and not r.get("refused")]
    progress(
        f"kept-set check {case}: NumPy == JAX(np bounds) at every level in {sum(bool(e) for e in eq)}/{len(eq)} sampled problems"
    )
    return rows


# ----------------------------------------------------------------------------- backend A vs B
def backend_a(case, n=4, s_stop=0.01, K=256):
    probs, truth = load_set(case)
    scale = START[probs[0].meta["scale"]]
    rng = np.random.default_rng(9)
    groups = group_by_model(probs)
    g = groups[int(rng.integers(len(groups)))]
    sample = g[:n]
    tables = SJ.build_tables()
    out = {}
    for be in ("A", "B"):
        cj = SJ.CertifiedJax(sample[0].field, scale, s_stop=s_stop, K=K, backend=be, tables=tables)
        t0 = time.perf_counter()
        res, tc = run_solver(cj, sample)
        out[be] = {"res": res, "wall_s": time.perf_counter() - t0}
    rows = []
    for p in sample:
        a, b = out["A"]["res"][p.label], out["B"]["res"][p.label]
        ia, ib = a["images"], b["images"]
        d = sg._dist(ia, ib)
        rows.append(
            {
                "label": p.label,
                "n_A": len(ia),
                "n_B": len(ib),
                "max_pair_dist": float(d.min(axis=1).max()) if d.size else 0.0,
                "kept_A": a.get("n_pass_levels"),
                "kept_B": b.get("n_pass_levels"),
                "flags_A": [a.get("overflow"), a.get("n_unresolved")],
                "flags_B": [b.get("overflow"), b.get("n_unresolved")],
            }
        )
        print(json.dumps(rows[-1]), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"backendA__{case}.json").write_text(
        json.dumps(
            {
                "case": case,
                "s_stop": s_stop,
                "K": K,
                "rows": rows,
                "wall_s": {k: v["wall_s"] for k, v in out.items()},
            },
            indent=1,
        )
    )
    progress(
        f"backend A vs B {case}: {len(rows)} problems, image counts equal in {sum(r['n_A'] == r['n_B'] for r in rows)}, "
        f'max position difference {max(r["max_pair_dist"] for r in rows):.1e}"'
    )


# ----------------------------------------------------------------------------- inflation
def inflation(case, n=8, s_stop=0.001, K=4096):
    probs, truth = load_set(case)
    scale = START[probs[0].meta["scale"]]
    rng = np.random.default_rng(11)
    pick = sorted(rng.choice(len(probs), size=min(n, len(probs)), replace=False).tolist())
    sample = [probs[i] for i in pick]
    tables = SJ.build_tables()
    res = {}
    for mode in ("np", "jax"):
        cj = SJ.CertifiedJax(
            sample[0].field, scale, s_stop=s_stop, K=K, backend="B", bound_mode=mode, tables=tables
        )
        res[mode], _ = run_solver(cj, sample)
    rows = []
    for p in sample:
        a, b = res["np"][p.label], res["jax"][p.label]
        if a["refused"]:
            continue
        rows.append(
            {
                "label": p.label,
                "sum_np": int(sum(a["n_pass_levels"])),
                "sum_jax": int(sum(b["n_pass_levels"])),
                "peak_np": int(max(a["n_pass_levels"])),
                "peak_jax": int(max(b["n_pass_levels"])),
                "final_np": int(a["n_pass_levels"][-1]),
                "final_jax": int(b["n_pass_levels"][-1]),
            }
        )
    tot_np = sum(r["sum_np"] for r in rows)
    tot_j = sum(r["sum_jax"] for r in rows)
    s = {
        "case": case,
        "problems": len(rows),
        "sum_kept_np": tot_np,
        "sum_kept_jax": tot_j,
        "inflation_sum": tot_j / max(tot_np, 1),
        "peak_np": max([r["peak_np"] for r in rows] or [0]),
        "peak_jax": max([r["peak_jax"] for r in rows] or [0]),
        "rows": rows,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"inflation__{case}.json").write_text(json.dumps(s, indent=1))
    msg = f"inflation {case}: sum kept JAX/np bounds = {s['inflation_sum']:.3f} ({tot_j}/{tot_np}), peak {s['peak_jax']} vs {s['peak_np']}"
    print(msg, flush=True)
    progress(msg)
    return s


# ----------------------------------------------------------------------------- static cost
def count_eqns(jaxpr):
    n = 0
    for e in jaxpr.eqns:
        n += 1
        for v in e.params.values():
            if hasattr(v, "jaxpr"):
                n += count_eqns(v.jaxpr if hasattr(v.jaxpr, "eqns") else v.jaxpr.jaxpr)
            elif hasattr(v, "eqns"):
                n += count_eqns(v)
    return n


def static(s_stop=0.01, Ks=(128, 512), Ss=(1, 8, 64), lower=True):
    tables = SJ.build_tables()
    rows = []
    for case in ("galaxy", "viz_cluster", "pandora"):
        probs, _ = load_set(case)
        p = probs[0]
        scale = START[p.meta["scale"]]
        for be in ("B", "A"):
            for K in Ks:
                cj = SJ.CertifiedJax(p.field, scale, s_stop=s_stop, K=K, backend=be, tables=tables)
                model, info = cj.model_from_lensmap(p.lensmap)
                P = info["n_profiles"]
                for S in Ss:
                    st = cj.static_cost(P, S)
                    st.update(case=case, backend=be, n_profiles=P, s_stop=s_stop)
                    if lower and S == 1:
                        r, _ = ratio_of(p.lensmap)
                        src = {
                            "beta": jnp.asarray(np.repeat(p.beta[None], S, 0)),
                            "ratio": jnp.asarray([r] * S),
                        }
                        cj.call_count["defl"] = 0
                        t0 = time.perf_counter()
                        jpr = jax.make_jaxpr(cj._solve_impl, static_argnums=2)(
                            model, src, cj.ref_of(info)
                        )
                        st["trace_s"] = time.perf_counter() - t0
                        st["defl_call_sites"] = cj.call_count["defl"]
                        fams = sum(1 for v in info["structure"]["counts"].values() if v)
                        st["profile_kernel_instances"] = cj.call_count["defl"] * (
                            P if be == "A" else fams
                        )
                        st["jaxpr_eqns"] = count_eqns(jpr.jaxpr)
                    rows.append(st)
                    print(
                        json.dumps(
                            {
                                k: st[k]
                                for k in (
                                    "case",
                                    "backend",
                                    "K",
                                    "S",
                                    "n_profiles",
                                    "per_source_total_eval_equiv",
                                    "per_model_points_traced",
                                    "largest_array_per_level_MB",
                                )
                                if k in st
                            }
                            | {
                                k: st[k]
                                for k in (
                                    "defl_call_sites",
                                    "profile_kernel_instances",
                                    "jaxpr_eqns",
                                    "trace_s",
                                )
                                if k in st
                            }
                        ),
                        flush=True,
                    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "static_cost.json").write_text(json.dumps(rows, indent=1, default=float))
    progress(f"static cost table written ({len(rows)} rows)")


# ----------------------------------------------------------------------------- gradient
def grad_check(s_stop=0.01, K=128):
    import copy
    import autolens as al

    probs, _ = load_set("galaxy")
    p = next(q for q in probs if True)
    tables = SJ.build_tables()
    out = {}
    for be in ("B", "A"):
        cj = SJ.CertifiedJax(p.field, 0.4, s_stop=s_stop, K=K, backend=be, tables=tables)
        model, info = cj.model_from_lensmap(p.lensmap)
        r, _ = ratio_of(p.lensmap)
        src = {"beta": jnp.asarray(p.beta[None]), "ratio": jnp.asarray([r])}
        if be == "B":

            def with_er(er):
                m = jax.tree_util.tree_map(lambda a: a, model)
                m["params"]["sie"]["b"] = jnp.asarray(er)[None]
                return m
        else:
            leaves, _ = jax.tree_util.tree_flatten_with_path(p.lensmap.raw_tracer)
            numeric = [pth for pth, l in leaves if not (isinstance(l, (str, bytes)) or l is None)]
            nvals = [l for _, l in leaves if not (isinstance(l, (str, bytes)) or l is None)]
            er_true = float(p.lensmap.raw_tracer.galaxies[0].mass.einstein_radius)
            # pytree keys are anonymous flat indices: find the leaf holding the SIE Einstein radius by value
            idx = [i for i, v in enumerate(nvals) if np.ndim(v) == 0 and float(v) == er_true]
            assert len(idx) == 1, idx

            def with_er(er, idx=idx[0]):
                tl = list(model["tleaves"])
                tl[idx] = jnp.asarray(er, dtype=jnp.float64)
                return {"tleaves": tl, "bdata": model["bdata"]}

        base = cj.solve(model, src, info)
        valid = np.asarray(base["image_valid"][0])
        k = int(np.nonzero(valid)[0][0])
        x0 = np.asarray(base["images"][0, k])

        def f(er, comp):
            o = cj._solve(with_er(er), src, cj.ref_of(info))
            return o["images"][0, k, comp]

        er0 = 1.6
        g = [float(jax.grad(lambda e: f(e, c))(er0)) for c in (0, 1)]
        h = 1e-5
        fd = []
        for c in (0, 1):
            vals = []
            for e in (er0 + h, er0 - h):
                o = cj.solve(with_er(e), src, info)
                im = np.asarray(o["images"][0])[np.asarray(o["image_valid"][0])]
                j = int(np.argmin(np.hypot(*(im - x0).T)))
                vals.append(im[j, c])
            fd.append((vals[0] - vals[1]) / (2 * h))
        rel = [abs(a - b) / max(abs(b), 1e-12) for a, b in zip(g, fd)]
        out[be] = {"image": x0.tolist(), "grad": g, "fd": fd, "rel_diff": rel}
        print(be, out[be], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "grad_check.json").write_text(json.dumps(out, indent=1))
    progress(
        "grad check: " + ", ".join(f"{k} rel diff {max(v['rel_diff']):.1e}" for k, v in out.items())
    )


def report():
    """Markdown tables from results/certified_jax/<case>__JAX<b>_<cfg>.json."""
    import glob

    rows = []
    for f in sorted(glob.glob(str(OUT / "*__JAX*_K*_s*.json"))):
        s = json.loads(open(f).read())["summary"]
        rows.append(s)
    cfgs = sorted({(r["K"], r["s_stop"]) for r in rows}, key=lambda t: (-t[0], -t[1]))
    order = list(TUNING) + sorted({r["case"] for r in rows} - set(TUNING))
    lines = []
    for K, ss in cfgs:
        sel = {r["case"]: r for r in rows if r["K"] == K and r["s_stop"] == ss}
        lines.append(f'\n### K = {K}, s_stop = {ss}"\n')
        lines.append(
            "| set | problems | refused | roots (accepted) | lost | lost outside field | SILENT | silent (strict) | "
            "spurious | dup | overflow | n_unres>0 | non-singular unres>0 | peak pass |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        tot = {}
        for c in order:
            if c not in sel:
                continue
            r = sel[c]
            vals = [
                r["problems"],
                r["refused"],
                r["roots_accepted_problems"],
                r["lost"],
                r["lost_outside_field"],
                r["silent_losses"],
                r.get("silent_losses_strict", "-"),
                r["spurious"],
                r["duplicates"],
                r["overflow_problems"],
                r["unresolved_problems"],
                r.get("unresolved_nonsingular_problems", "-"),
                r["peak_pass_max"],
            ]
            for k, v in zip(range(len(vals)), vals):
                if isinstance(v, int) and k != 12:
                    tot[k] = tot.get(k, 0) + v
            lines.append(f"| {c} | " + " | ".join(str(v) for v in vals) + " |")
        lines.append("| **total** | " + " | ".join(str(tot.get(k, "")) for k in range(12)) + " | |")
    txt = "\n".join(lines)
    (OUT / "tables.md").write_text(txt)
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what")
    ap.add_argument("case", nargs="?")
    ap.add_argument("--configs", default="K512_s0.1,K512_s0.03,K512_s0.01,K512_s0.001")
    ap.add_argument("--backend", default="B")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--n-newton", type=int, default=12)
    ap.add_argument("--s-stop", type=float, default=0.001)
    a = ap.parse_args()
    if a.what == "sweep":
        sweep(a.case, a.configs.split(","), a.backend, a.n_newton)
    elif a.what == "kept":
        kept(a.case, a.n, a.s_stop)
    elif a.what == "inflation":
        inflation(a.case, a.n, a.s_stop)
    elif a.what == "backend_a":
        backend_a(a.case, a.n, a.s_stop)
    elif a.what == "static":
        static(a.s_stop)
    elif a.what == "grad":
        grad_check()
    elif a.what == "report":
        report()
    else:
        raise SystemExit(a.what)


if __name__ == "__main__":
    main()
