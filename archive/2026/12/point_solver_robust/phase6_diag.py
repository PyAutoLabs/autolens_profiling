"""Phase 6 part A (2026-11-30): where do the kept cells of the certified JAX search sit?

usage: python phase6_diag.py <set> [--K 2048] [--labels a,b] [--all]

Runs the phase-5 configuration with K large enough that nothing overflows (record_levels=True), then classifies every
kept cell at every level (priority order):
  (iii) "image/critical": a true image (NumPy uncapped roots for ell_wild_smacs, oracle roots for the tuning sets, any |mu|)
        lies within R + s of the centroid, or det A changes sign among the centroid and 6 points at distance R round it
        (the cell meets a critical curve);
  (i)   "tiny-core": the centroid is within R + 2 s of the centre of a CORED piece whose core is smaller than the cell
        side s (spherical dPIE with ra > 0, elliptical dPIE pieces PIE(ra) with amp > 0 or PIE(rs) with amp > 0);
  (ii)  "zero-core": within R + 2 s of a zero-core centre (SIS, SIE incl. zero-core elliptical-dPIE SIE pieces,
        spherical dPIE with ra = 0);
  (iv)  "other".
Also: per level, the number of distinct cored centres (core < s) that have a kept cell within R + 2 s.
Output results/phase6/diag_<set>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import jax
import jax.numpy as jnp

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import solver_certified_jax as SJ  # noqa: E402
import run_certified_jax as rcj  # noqa: E402
import cases as cs  # noqa: E402

OUT = cs.RESULTS / "phase6"
P5 = "K128_s0.01_ck_kn32_cc64_sr4_cr256_mf0.1_p5"


def centres_of(params):
    """(cored centres (n,2), their small core (n,), zero-core centres (m,2))."""
    cc, ccore, zc = [], [], []
    p = params.get("pie")
    if p is not None and p["amp"].shape[0]:
        a = np.asarray(p["amp"]); c = np.asarray(p["c"]); core = np.asarray(p["core"])
        for i in range(len(a)):
            if a[i] > 0:                           # the small-core piece of a cored elliptical dPIE (+K PIE(min core))
                cc.append(c[i]); ccore.append(core[i])
    p = params["dpie"]
    if p["b0"].shape[0]:
        for c, ra, rs in zip(np.asarray(p["c"]), np.asarray(p["ra"]), np.asarray(p["rs"])):
            if ra > 0:
                cc.append(c); ccore.append(min(ra, rs))
            else:
                zc.append(c)
    for f in ("sis", "sie"):
        if params[f]["b"].shape[0]:
            zc += list(np.asarray(params[f]["c"]))
    a2 = lambda v: np.asarray(v, float).reshape(-1, 2)
    return a2(cc), np.asarray(ccore, float), a2(zc)


def det_A(params, X, ratio):
    J = jax.vmap(jax.jacfwd(lambda z: SJ.defl_B(params, z[None])[0]))(jnp.asarray(X))
    A = jnp.eye(2)[None] - ratio * J
    return np.asarray(A[:, 0, 0] * A[:, 1, 1] - A[:, 0, 1] * A[:, 1, 0])


def classify(params, ratio, cents, valid, sides, roots):
    cc, ccore, zc = centres_of(params)
    rows = []
    for lev in range(len(sides)):
        g = np.asarray(cents[lev])[np.asarray(valid[lev])]
        s = float(sides[lev]); R = s / np.sqrt(3.0)
        n = len(g)
        if n == 0:
            rows.append({"level": lev, "side": s, "kept": 0, "image_crit": 0, "tiny_core": 0, "zero_core": 0, "other": 0,
                         "n_tiny_centres": 0})
            continue
        ang = np.linspace(0, 2 * np.pi, 6, endpoint=False)
        P = np.concatenate([g[:, None], g[:, None] + R * np.stack([np.sin(ang), np.cos(ang)], 1)[None]], 1).reshape(-1, 2)
        dt = det_A(params, P, ratio).reshape(n, 7)
        crit = (np.sign(dt) != np.sign(dt[:, :1])).any(1)
        img = np.zeros(n, bool)
        if len(roots):
            d = np.hypot(*(g[:, None] - roots[None]).transpose(2, 0, 1)).min(1)
            img = d <= R + s
        ic = img | crit
        tiny = np.zeros(n, bool); ntc = 0
        sel = ccore < s
        if sel.any():
            dc = np.hypot(*(g[:, None] - cc[sel][None]).transpose(2, 0, 1))
            near = dc <= R + 2 * s
            tiny = near.any(1)
            ntc = int(near.any(0).sum())
        zero = np.zeros(n, bool)
        if len(zc):
            dz = np.hypot(*(g[:, None] - zc[None]).transpose(2, 0, 1)).min(1)
            zero = dz <= R + 2 * s
        c1 = ~ic & tiny
        c2 = ~ic & ~tiny & zero
        c4 = ~ic & ~tiny & ~zero
        rows.append({"level": lev, "side": s, "kept": int(n), "image_crit": int(ic.sum()), "tiny_core": int(c1.sum()),
                     "zero_core": int(c2.sum()), "other": int(c4.sum()), "n_tiny_centres": ntc,
                     "tiny_core_any": int(tiny.sum())})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set")
    ap.add_argument("--K", type=int, default=2048)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--cfg", default=None)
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
    cfg = a.cfg or P5.replace("K128", f"K{a.K}")
    K, s_stop, opts = rcj.parse_config(cfg)
    cj = SJ.CertifiedJax(probs[0].field, scale, s_stop=s_stop, K=K, backend="B", tables=SJ.build_tables(), record_levels=True, **opts)
    t0 = time.time()
    res = {}
    out = {}
    for grp in rcj.group_by_model(probs):
        model, info = cj.model_from_lensmap(grp[0].lensmap)
        if model is None:
            continue
        for p in grp:
            ratio = rcj.ratio_of(p.lensmap)[0]
            src = {"beta": jnp.asarray(np.array([p.beta, p.beta])), "ratio": jnp.asarray(np.array([ratio, ratio]))}
            o = jax.tree_util.tree_map(np.asarray, cj.solve(model, src, info))
            o = {k: v[0] for k, v in o.items()}
            rows = classify(model["params"], ratio, o["level_centroids"], o["level_valid"], cj.sides, roots_of(p))
            out[p.label] = {"overflow": bool(o["overflow"]), "n_pass_levels": o["n_pass_levels"].tolist(),
                            "peak": int(o["n_pass_max"]), "levels": rows}
            (OUT / f"diag_{a.set}{'' if a.cfg is None else '_' + a.cfg}.json").write_text(json.dumps(out, indent=1))
            print(f"{time.time() - t0:.0f}s", p.label, int(o["n_pass_max"]), [(r["kept"], r["image_crit"], r["tiny_core"], r["zero_core"], r["other"]) for r in rows],
                  flush=True)
    (OUT / f"diag_{a.set}{'' if a.cfg is None else '_' + a.cfg}.json").write_text(json.dumps(out, indent=1))
    print(f"done {len(out)} problems in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
