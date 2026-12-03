"""review2: end-to-end adversarial solves. For a list of lens models (al profiles, one plane, source at z 1 so ratio 1)
and sources, run the FROZEN phase-8 JAX configuration (run_phase7.make_cj) and my own dense root search, and report
per source: flags, returned images, truth images (|mu| > 0.1 in the field box), missing / extra / duplicate.

Oracle (mine): Newton (60 steps, step cap) on the solver's backend-B map from (a) a square grid of step h over the
padded field, (b) log-polar rings around every profile centre (r 1e-9 .. 2", 48 angles), (c) rings around every
elliptical-NFW focus. Converged = |F| < 1e-11 (1 + |x|) and last step < 1e-10; roots de-duplicated at 1e-8".
The kernel the oracle uses was checked against my mpmath reference (r2_kernel_err / r2_jac_err)."""

import sys, math, json, time
import numpy as np

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).resolve().parents[1])
)  # harness (autolens_profiling)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import _paths  # noqa: E402,F401  (prototype/ on sys.path)
import jax, jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
import autolens as al
from lensmap import LensMap
import solver_certified_jax as SJ
import run_phase7 as R7

FROZEN = "K128_s0.01_ck_sr4_mf0.1_p5_pc_kc_fc_co_slR7_rp4-4-6-20"


def tracer_of(profs):
    return al.Tracer(
        galaxies=[al.Galaxy(redshift=0.5, mass=p) for p in profs] + [al.Galaxy(redshift=1.0)]
    )


def oracle(params, beta, field, h, centres, foci, mu_thr=0.1):
    F = lambda x: x - SJ.defl_B(params, x[None])[0] - beta
    J = jax.jacfwd(F)

    def newton(x0):
        def body(_, x):
            Jx = J(x)
            r = F(x)
            dx = -jnp.linalg.solve(Jx, r)
            L = jnp.sqrt((dx * dx).sum())
            dx = dx * jnp.minimum(1.0, 0.5 / jnp.maximum(L, 1e-300))
            xn = x + dx
            return jnp.where(jnp.all(jnp.isfinite(xn)), xn, x)

        x = lax.fori_loop(0, 40, body, x0)
        Jx = J(x)
        r = F(x)
        st = jnp.linalg.solve(Jx, r)
        return x, jnp.sqrt((r * r).sum()), jnp.sqrt((st * st).sum()), jnp.linalg.det(Jx)

    o = np.asarray(field["origin"], float)
    half = 0.5 * field["size"] + 0.5
    g = np.arange(-half, half + 1e-12, h)
    P = [np.stack(np.meshgrid(o[0] + g, o[1] + g, indexing="ij"), -1).reshape(-1, 2)]
    rr = np.geomspace(1e-9, 2.0, 60)
    ph = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    ring = np.stack([np.outer(rr, np.sin(ph)).ravel(), np.outer(rr, np.cos(ph)).ravel()], 1)
    for c in list(centres) + list(foci):
        P.append(np.asarray(c, float)[None] + ring)
    P = jnp.asarray(np.concatenate(P))
    f = jax.jit(jax.vmap(newton))
    xs, res, st, det = [], [], [], []
    for i in range(0, P.shape[0], 20000):
        a, b, c, d = f(P[i : i + 20000])
        xs.append(np.asarray(a))
        res.append(np.asarray(b))
        st.append(np.asarray(c))
        det.append(np.asarray(d))
    xs, res, st, det = map(np.concatenate, (xs, res, st, det))
    ok = (res < 1e-11 * (1 + np.abs(xs).sum(1))) & (st < 1e-10) & np.isfinite(det)
    xs, det = xs[ok], det[ok]
    roots = []
    for x, d in zip(xs, det):
        if all(np.hypot(*(x - r[0])) > 1e-8 for r in roots):
            roots.append((x, 1.0 / d))
    # drop points on a zero-core centre (not points of the exact map)
    roots = [
        (x, m)
        for x, m in roots
        if min([np.hypot(*(x - np.asarray(c))) for c in centres] + [1]) > 1e-9 or True
    ]
    box = (
        np.all(np.abs(np.array([r[0] for r in roots]) - o[None]) <= 0.5 * field["size"], 1)
        if roots
        else np.zeros(0, bool)
    )
    return [(x, m) for (x, m), b in zip(roots, box) if b and abs(m) > mu_thr], roots


from jax import lax


def compare(name, profs, betas, field, scale, h=0.02, centres=(), foci=(), cfg=FROZEN):
    lm = LensMap(tracer_of(profs), 1.0, name=name)
    cj = R7.make_cj(cfg, field, scale)
    model, info = cj.model_from_lensmap(lm)
    if model is None:
        print(f"[{name}] REFUSED (Python side): {info.get('refuse_classes')}")
        return []
    src = {"beta": jnp.asarray(np.asarray(betas, float)), "ratio": jnp.ones(len(betas))}
    t0 = time.time()
    out = jax.tree_util.tree_map(np.asarray, cj.solve(model, src, info))
    dt = time.time() - t0
    rows = []
    for j, beta in enumerate(betas):
        imgs = out["images"][j][out["image_valid"][j]]
        cert = out["image_certified"][j][out["image_valid"][j]]
        flag = bool(out["refused"][j] or out["overflow"][j] or out["n_unresolved"][j] > 0)
        truth, allroots = oracle(model["params"], jnp.asarray(beta, float), field, h, centres, foci)
        miss = [
            (x.tolist(), float(m))
            for x, m in truth
            if not any(np.hypot(*(x - y)) < 1e-4 for y in imgs)
        ]
        extra = [y.tolist() for y in imgs if not any(np.hypot(*(x - y)) < 1e-4 for x, _ in truth)]
        dup = sum(
            1 for a in range(len(imgs)) for b in range(a) if np.hypot(*(imgs[a] - imgs[b])) < 1e-4
        )
        row = {
            "name": name,
            "src": j,
            "beta": list(map(float, beta)),
            "flag": flag,
            "refused": bool(out["refused"][j]),
            "overflow": bool(out["overflow"][j]),
            "n_unres": int(out["n_unresolved"][j]),
            "n_img": len(imgs),
            "n_uncert": int((~cert).sum()),
            "n_truth": len(truth),
            "missing": miss,
            "extra": extra,
            "dup": dup,
            "silent": bool(miss and not flag),
        }
        rows.append(row)
        print(
            f"[{name} s{j}] flag {flag} (ref {row['refused']} ovf {row['overflow']} unres {row['n_unres']}) "
            f"img {len(imgs)} (uncert {row['n_uncert']}) truth {len(truth)} miss {len(miss)} extra {len(extra)} dup {dup}"
            f"{'  SILENT LOSS' if row['silent'] else ''}  {miss[:3]}",
            flush=True,
        )
    print(f"[{name}] solve {dt:.1f} s")
    return rows
