"""Score an external code's images against the project's truth, per problem (2026-12-03).

usage (from scripts/): python external/ext_score.py <code> <set> <setting>[,<setting>...] [--models A:B]
  code     lenstool | glafic | lenstronomy
  set      galaxy viz_cluster pandora ell_cluster_unseen ell_wild_smacs real_a2744_ell nfwe_cluster nfwe_real_a2744
  setting  lenstool: nombre (e.g. 31);  glafic: pix_poi/maxlev (e.g. 3.0/5);  lenstronomy: min_distance (e.g. 0.25)
Writes results/external/score_<code>_<set>.json (one entry per setting; reruns replace that setting).

Truth: results/truth/<set>.json (lattice oracle) where it exists, else the uncapped NumPy certified runs
(phase7 *__numpy7.json, phase8 *__numpy8.json), as the phase 7/8 validations used. Problems whose truth is refused or
has unresolved cells are skipped and counted. Counted truth images: accepted, |mu| > 0.1, inside the field box.
Matching: one-to-one (Hungarian) at 0.01" (the project's tolerance) and at 0.05" (separates "not found" from "found
but less precise than 0.01""). A returned image with no truth partner within 0.05" of ANY truth root is "extra"; its
PyAutoGalaxy source-plane residual is recorded.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import _paths  # noqa: E402

import ext_models as E  # noqa: E402

RES = _paths.RESULTS
OUT = RES / "external"
MU_THR = 0.1
TOLS = (0.01, 0.05)


def load_set(name):
    import ral1_run as R1

    probs, _ = R1.load_set(name)
    return probs


def truth_for(name):
    f = RES / "truth" / f"{name}.json"
    if f.exists():
        t = json.loads(f.read_text())["problems"]

        def get(p):
            rec = t.get(p.truth_key)
            if rec is None:
                return None, "no_truth"
            roots = [
                (r["position"][1], r["position"][0], r["magnification"])
                for r in rec["roots"]
                if r["accepted"]
            ]
            return roots, None

        return get, str(f.relative_to(RES))
    for g in (RES / "phase7" / f"{name}__numpy7.json", RES / "phase8" / f"{name}__numpy8.json"):
        if g.exists():
            t = json.loads(g.read_text())

            def get(p, t=t):
                rec = t.get(p.label)
                if rec is None:
                    return None, "no_truth"
                if rec.get("refused"):
                    return None, "refused"
                if rec.get("n_unresolved", 0) > 0 or rec.get("missing"):
                    return None, "truth_unresolved"
                return [(r["position"][1], r["position"][0], r["mu"]) for r in rec["roots"]], None

            return get, str(g.relative_to(RES))
    raise SystemExit(f"no truth for {name}")


def in_field(p, x, y):
    oy, ox = p.field["origin"]
    h = p.field["size"] / 2
    return abs(x - ox) <= h and abs(y - oy) <= h


def match(T, I, tol):
    if not len(T) or not len(I):
        return []
    d = np.hypot(T[:, None, 0] - I[None, :, 0], T[:, None, 1] - I[None, :, 1])
    a, b = linear_sum_assignment(np.where(d <= tol, d, 1e6))
    return [(i, j, d[i, j]) for i, j in zip(a, b) if d[i, j] <= tol]


def score_problem(p, roots, imgs):
    roots_all = np.array([[x, y] for x, y, _ in roots]).reshape(-1, 2)
    T = np.array([[x, y] for x, y, mu in roots if abs(mu) > MU_THR and in_field(p, x, y)]).reshape(
        -1, 2
    )
    mus = [mu for x, y, mu in roots if abs(mu) > MU_THR and in_field(p, x, y)]
    I = np.asarray(imgs, float).reshape(-1, 2)
    I = I[[in_field(p, x, y) for x, y in I]] if len(I) else I
    row = {"label": p.label, "n_truth": int(len(T)), "n_returned": int(len(I))}
    for tol in TOLS:
        m = match(T, I, tol)
        lost = sorted(set(range(len(T))) - {i for i, _, _ in m})
        row[f"lost@{tol}"] = len(lost)
        if tol == TOLS[0]:
            row["lost_detail"] = [{"pos": T[i].tolist(), "mu": float(mus[i])} for i in lost]
            row["max_match_dist"] = float(max((d for _, _, d in m), default=0.0))
    # extras: returned images not within the loose tolerance of any truth root (any |mu|, in or out of field)
    ex = []
    for j, (x, y) in enumerate(I):
        if (
            not len(roots_all)
            or np.min(np.hypot(roots_all[:, 0] - x, roots_all[:, 1] - y)) > TOLS[-1]
        ):
            ex.append([float(x), float(y)])
    if ex:
        b = E.beta_ref(p, np.array(ex))
        row["extra"] = [
            {"pos": e, "residual": float(np.hypot(*(bb - p.beta[::-1])))} for e, bb in zip(ex, b)
        ]
    row["n_extra"] = len(ex)
    return row


def run_code(code, setting, model, field, betas):
    if code == "lenstool":
        import ext_lenstool as X

        return X.images(model, field, betas, int(setting), repeats=0)
    if code == "glafic":
        import ext_glafic as X

        pp, ml = setting.split("/")
        return X.images(model, field, betas, float(pp), int(ml), repeats=0)
    if code == "lenstronomy":
        import ext_lenstronomy as X

        return X.images(model, field, betas, float(setting), repeats=0)
    raise SystemExit(code)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("code")
    ap.add_argument("set")
    ap.add_argument("settings")
    ap.add_argument("--models", default="")
    a = ap.parse_args()
    import run_certified_jax as rcj

    probs = load_set(a.set)
    groups = rcj.group_by_model(probs)
    if a.models:
        i, j = (int(v) for v in a.models.split(":"))
        groups = groups[i:j]
    get, tsrc = truth_for(a.set)
    OUT.mkdir(parents=True, exist_ok=True)
    fout = (
        OUT / f"score_{a.code}_{a.set}{'__m' + a.models.replace(':', '-') if a.models else ''}.json"
    )
    old = json.loads(fout.read_text()) if fout.exists() else {}
    for setting in a.settings.split(","):
        rows, skipped, unsupported, t0 = [], {}, None, time.time()
        for g in groups:
            # one call per (model, source redshift)
            byz = {}
            for p in g:
                byz.setdefault(float(p.lensmap.source_redshift), []).append(p)
            for zs, ps in byz.items():
                tr = [(p, *get(p)) for p in ps]
                for p, r, why in tr:
                    if r is None:
                        skipped[why] = skipped.get(why, 0) + 1
                use = [(p, r) for p, r, why in tr if r is not None]
                if not use:
                    continue
                m = E.model_of(use[0][0])
                try:
                    ims, info = run_code(
                        a.code, setting, m, use[0][0].field, [p.beta[::-1] for p, _ in use]
                    )
                except ValueError as e:
                    if type(e).__name__ == "Unsupported":
                        unsupported = str(e)
                        break
                    raise
                for (p, r), im in zip(use, ims):
                    rows.append(score_problem(p, r, im))
            if unsupported:
                break
        s = {
            "setting": setting,
            "truth": tsrc,
            "n_problems": len(rows),
            "skipped": skipped,
            "unsupported": unsupported,
            "wall_s": time.time() - t0,
            "run": time.strftime("%Y-%m-%d %H:%M"),
        }
        if rows:
            s["n_truth"] = sum(r["n_truth"] for r in rows)
            for tol in TOLS:
                s[f"lost@{tol}"] = sum(r[f"lost@{tol}"] for r in rows)
                s[f"problems_with_loss@{tol}"] = sum(r[f"lost@{tol}"] > 0 for r in rows)
            s["n_extra"] = sum(r["n_extra"] for r in rows)
            s["max_match_dist"] = max(r["max_match_dist"] for r in rows)
        print(json.dumps(s), flush=True)
        old[setting] = {"summary": s, "rows": rows}
        fout.write_text(json.dumps(old, indent=1))


if __name__ == "__main__":
    main()
