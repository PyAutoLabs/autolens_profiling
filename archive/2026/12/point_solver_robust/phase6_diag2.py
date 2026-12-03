"""Phase 6 part A, second pass (2026-11-30): per kept cell and level, WHY it is kept.

usage: python phase6_diag2.py <set> [--K 1024] [--labels a,b]

Runs the phase-5 configuration with K large (no overflow), record_levels=True (kept cells' vertices), then for every kept
cell (side s, circumradius R, traced triangle T, dist = dist(beta, T), eps = the solver's eps_T):
  image      a true image (uncapped NumPy roots for ell_*, oracle roots otherwise; any |mu|) within R + s of the centroid
  critical   else, det A changes sign among the centroid and 6 points at distance R (the cell meets a critical curve);
             split into "member" (centroid within 3" of a member centre) and "cluster" (elsewhere)
  tiny-core  else, within R + 2 s of a cored centre with core < s
  zero-core  else, within R + 2 s of a zero-core centre
  other      the rest
and, independently, "member-bound": the cell would be discarded if the member pieces contributed nothing to eps
(dist > r eps_without_members + delta_fp), i.e. it is kept only because of the members' interpolation bounds.
Members: every profile after the first n_halo (ell_wild_smacs: 5 halos; Pandora / tuning sets: profiles with
b <= 2" (einstein radius / b0)).
Output results/phase6/diag2_<set>.json and a per-level table on stdout.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import solver_certified_jax as SJ  # noqa: E402
import run_certified_jax as rcj  # noqa: E402
import cases as cs  # noqa: E402
import phase6_diag as D1  # noqa: E402

OUT = cs.RESULTS / "phase6"
P5 = "K128_s0.01_ck_kn32_cc64_sr4_cr256_mf0.1_p5"


def member_mask(params, case):
    """dict family -> bool array: entries that belong to members."""
    m = {}
    for fam in ("sis", "sie", "dpie", "nfw", "pie"):
        p = params.get(fam)
        if p is None:
            continue
        amp = {"sis": "b", "sie": "b", "dpie": "b0", "nfw": "ks", "pie": "amp"}[fam]
        n = p[amp].shape[0]
        if case.startswith("ell_wild_smacs") or case.startswith("ell_members"):
            # pieces are stacked in profile order: the 5 halos come first (2 pieces each; SIE pieces of zero-core halos
            # are none here since every halo core is > 0 in these draws except possibly O3-O5)
            if fam == "pie":
                m[fam] = np.arange(n) >= 10
            elif fam == "sie":
                m[fam] = np.ones(n, bool)        # zero-core elliptical pieces: members (approximation)
            else:
                m[fam] = np.ones(n, bool)
        else:
            a = np.abs(np.asarray(p[amp]))
            m[fam] = a <= 2.0 if fam != "nfw" else np.zeros(n, bool)
    return m


def without(params, mm):
    out = {f: dict(v) for f, v in params.items()}
    for fam, mask in mm.items():
        amp = {"sis": "b", "sie": "b", "dpie": "b0", "nfw": "ks", "pie": "amp"}[fam]
        if params[fam][amp].shape[0]:
            out[fam][amp] = jnp.where(jnp.asarray(mask), 0.0, params[fam][amp])
    return out


def centres_members(params, mm):
    cc = []
    for fam, mask in mm.items():
        if params[fam]["c"].shape[0]:
            cc.append(np.asarray(params[fam]["c"])[mask])
    return np.concatenate(cc) if cc else np.zeros((0, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set")
    ap.add_argument("--K", type=int, default=1024)
    ap.add_argument("--labels", default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rcj._RATIO.clear()
    if a.set.startswith("ell_"):
        import cases_elliptical as ce
        probs, truth = ce.load_set_e(a.set)
        npr = json.loads((cs.RESULTS / "elliptical" / f"{a.set}__numpy.json").read_text())
        roots_of = lambda p: np.asarray([r["position"] for r in npr.get(p.label, {"roots": []})["roots"]], float).reshape(-1, 2)
        scale = 2.0
    else:
        probs, truth = rcj.load_set(a.set)
        roots_of = lambda p: np.asarray([r["position"] for r in truth["problems"][p.truth_key]["roots"]], float).reshape(-1, 2)
        scale = rcj.START[probs[0].meta["scale"]]
    if a.labels:
        want = set(a.labels.split(","))
        probs = [p for p in probs if p.label in want]
    K, s_stop, opts = rcj.parse_config(P5.replace("K128", f"K{a.K}"))
    cj = SJ.CertifiedJax(probs[0].field, scale, s_stop=s_stop, K=K, backend="B", tables=SJ.build_tables(), record_levels=True, **opts)
    bnd = cj.bounds
    t0 = time.time()
    out = {}
    eps_fn = jax.jit(lambda prm, g, V, s: bnd.eps_parts(prm, {}, g, V, s))
    tr_fn = jax.jit(lambda prm, X, r: X - r * SJ.defl_B(prm, X))
    det_fn = jax.jit(lambda prm, X, r: (lambda A: A[:, 0, 0] * A[:, 1, 1] - A[:, 0, 1] * A[:, 1, 0])(
        jnp.eye(2)[None] - r * jax.vmap(jax.jacfwd(lambda z: SJ.defl_B(prm, z[None])[0]))(X)))
    dist_fn = jax.jit(lambda T, b: SJ.tri_distance(T, b))
    for grp in rcj.group_by_model(probs):
        model, info = cj.model_from_lensmap(grp[0].lensmap)
        if model is None:
            continue
        params = model["params"]
        mm = member_mask(params, a.set)
        p_nom = without(params, mm)
        mcent = centres_members(params, mm)
        cc, ccore, zc = D1.centres_of(params)
        for p in grp:
            ratio = rcj.ratio_of(p.lensmap)[0]
            src = {"beta": jnp.asarray(np.array([p.beta, p.beta])), "ratio": jnp.asarray(np.array([ratio, ratio]))}
            o = jax.tree_util.tree_map(np.asarray, cj.solve(model, src, info))
            o = {k: v[0] for k, v in o.items()}
            dfp = float(bnd.delta_fp(params, {}, cj.half, ratio, cj.n_profiles))
            roots = roots_of(p)
            rows = []
            for lev, s in enumerate(cj.sides):
                v = o["level_valid"][lev]
                V = o["level_V"][lev][v]
                n = len(V)
                rec = {"level": lev, "side": float(s), "kept": int(n)}
                if n == 0:
                    rows.append(rec)
                    continue
                g = V.mean(1)
                R = s / np.sqrt(3)
                Vp = np.concatenate([V, np.repeat(V[:1], K - n, 0)]) if n < K else V     # fixed shape: one compile
                T = np.asarray(tr_fn(params, jnp.asarray(Vp.reshape(-1, 2)), ratio)).reshape(Vp.shape)
                dist = np.asarray(dist_fn(jnp.asarray(T), jnp.asarray(p.beta)))[:n]
                T = T[:n]
                tn, nn = [np.asarray(x)[:n] for x in eps_fn(p_nom, jnp.asarray(Vp.mean(1)), jnp.asarray(Vp), float(s))]
                eps_nom = ratio * (tn + nn) + dfp
                member_bound = dist > eps_nom
                ang = np.linspace(0, 2 * np.pi, 6, endpoint=False)
                P = np.concatenate([g[:, None], g[:, None] + R * np.stack([np.sin(ang), np.cos(ang)], 1)[None]], 1).reshape(-1, 2)
                Pp = np.concatenate([P, np.repeat(P[:1], 7 * K - len(P), 0)]) if len(P) < 7 * K else P
                dt = np.asarray(det_fn(params, jnp.asarray(Pp), ratio))[: 7 * n].reshape(n, 7)
                crit = (np.sign(dt) != np.sign(dt[:, :1])).any(1)
                img = np.zeros(n, bool)
                if len(roots):
                    img = np.hypot(*(g[:, None] - roots[None]).transpose(2, 0, 1)).min(1) <= R + s
                near_m = np.hypot(*(g[:, None] - mcent[None]).transpose(2, 0, 1)).min(1) <= 3.0 if len(mcent) else np.zeros(n, bool)
                tiny = np.zeros(n, bool)
                sel = ccore < s
                if sel.any():
                    tiny = (np.hypot(*(g[:, None] - cc[sel][None]).transpose(2, 0, 1)) <= R + 2 * s).any(1)
                zero = (np.hypot(*(g[:, None] - zc[None]).transpose(2, 0, 1)).min(1) <= R + 2 * s) if len(zc) else np.zeros(n, bool)
                c_img = img
                c_crit = ~img & crit
                c_tiny = ~img & ~crit & tiny
                c_zero = ~img & ~crit & ~tiny & zero
                c_oth = ~img & ~crit & ~tiny & ~zero
                rec.update(image=int(c_img.sum()), critical_member=int((c_crit & near_m).sum()),
                           critical_cluster=int((c_crit & ~near_m).sum()), tiny_core=int(c_tiny.sum()), zero_core=int(c_zero.sum()),
                           other=int(c_oth.sum()), member_bound=int(member_bound.sum()),
                           member_bound_not_image=int((member_bound & ~img).sum()),
                           near_member_3as=int(near_m.sum()))
                rows.append(rec)
            out[p.label] = {"peak": int(o["n_pass_max"]), "n_pass_levels": o["n_pass_levels"].tolist(), "levels": rows}
            (OUT / f"diag2_{a.set}.json").write_text(json.dumps(out, indent=1))
            print(f"{time.time() - t0:.0f}s {p.label} peak {int(o['n_pass_max'])}: " + " | ".join(
                f"L{r['level']} {r['kept']}: img {r.get('image', 0)} critM {r.get('critical_member', 0)} critC {r.get('critical_cluster', 0)} "
                f"tiny {r.get('tiny_core', 0)} zero {r.get('zero_core', 0)} oth {r.get('other', 0)} mbound {r.get('member_bound', 0)}"
                for r in rows[:6]), flush=True)
    print(f"done {len(out)} problems in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
