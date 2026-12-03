"""Tests of the elliptical-NFW Jacobian (2026-12-02). Writes results/elliptical_nfw/jac_*.json.

    python test_nfw_elliptical_jac.py measure        # autodiff (jacfwd, jacrev) of the plain kernel and of nfw_frame_j
                                                     # vs a 60-digit mpmath Jacobian; det A and mu errors on a lens
    python test_nfw_elliptical_jac.py transforms     # jit / vmap / jacrev / a further derivative in the parameters
    python test_nfw_elliptical_jac.py property SEED N    # N random points (weighted to foci, centre, q -> 1) vs mpmath
    python test_nfw_elliptical_jac.py recheck        # values unchanged: recompute deflection.json errors bit for bit
Reference: nfw_elliptical_jac.jac_mp (4th-order differences of the closed form at 60 digits, h = 1e-10 min(r, 1));
checked against the independent Keeton-integral Jacobian (jac_keeton_mp) at 40 points in `measure`.
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = __import__("_paths").RESULTS / "elliptical_nfw"
EPS = 2.220446049250313e-16
NPROC = 2
TOL_ULP = 16.0  # stated accuracy of nfw_frame_j's Jacobian: |dJ|_max <= TOL_ULP eps max(1, |J|_max) (see summary)


def _log(m):
    print(m, flush=True)


def _ref(args):
    import nfw_elliptical_jac as NJ

    x1, x2, q = args
    return NJ.jac_mp(x1, x2, q)


def _jacs(x1, x2, q):
    """(n,2,2) Jacobians: plain-kernel jacfwd, plain jacrev, new jacfwd, new jacrev (rows alpha_x', alpha_y')."""
    import jax
    import jax.numpy as jnp
    import nfw_elliptical as NE
    import nfw_elliptical_jac as NJ

    fp = lambda X, q: jnp.stack(NE.nfw_frame(X[0], X[1], q))
    fn = lambda X, q: jnp.stack(NJ.nfw_frame_j(X[0], X[1], q))
    X = jnp.asarray(np.stack([x1, x2], 1))
    Q = jnp.asarray(q)
    out = []
    for f in (fp, fn):
        for jf in (jax.jacfwd, jax.jacrev):
            out.append(np.asarray(jax.jit(jax.vmap(jf(f), in_axes=(0, 0)))(X, Q)))
    return out


def _err(J, R):
    d = np.abs(J - R).reshape(len(R), -1).max(1)
    n = np.abs(R).reshape(len(R), -1).max(1)
    return d, d / np.maximum(n, 1e-300), d / (EPS * np.maximum(n, 1.0))


def measure_points(rng):
    pts = []
    for q in (0.2, 0.3, 0.5, 0.7, 0.9, 0.99, 0.999, 0.9999, 1.0):
        e = math.sqrt((1 - q) * (1 + q))
        if e > 0:
            for dl in (
                0.0,
                1e-16,
                1e-14,
                1e-12,
                1e-10,
                1e-8,
                1e-6,
                1e-4,
                1e-3,
                1e-2,
                3e-2,
                0.1,
                0.3,
            ):
                for k in range(8 if dl > 0 else 1):
                    th = 2 * math.pi * (k + rng.uniform()) / 8
                    s = 1.0 if k % 2 == 0 else -1.0
                    pts.append(
                        (
                            s * e + dl * math.cos(th),
                            dl * math.sin(th),
                            q,
                            f"focus {dl:g}",
                            dl / max(e, 1e-300),
                        )
                    )
        for r in (1e-12, 1e-10, 1e-8, 1e-6, 1e-5, 1e-4, 1e-3):
            for k in range(4):
                th = k * math.pi / 4 + 0.1
                pts.append((r * math.cos(th), r * math.sin(th), q, f"centre {r:g}", np.nan))
        for _ in range(20):
            r = math.exp(rng.uniform(math.log(1e-3), math.log(1e3)))
            th = rng.uniform(0, 2 * math.pi)
            pts.append((r * math.cos(th), r * math.sin(th), q, "generic", np.nan))
    return pts


def run_measure():
    import nfw_elliptical_jac as NJ

    t0 = time.time()
    rng = np.random.default_rng(424242)
    pts = measure_points(rng)
    with Pool(NPROC) as pool:
        R = np.array(pool.map(_ref, [(p[0], p[1], p[2]) for p in pts], chunksize=16))
    x1 = np.array([p[0] for p in pts])
    x2 = np.array([p[1] for p in pts])
    q = np.array([p[2] for p in pts])
    tags = [p[3] for p in pts]
    Jpf, Jpr, Jnf, Jnr = _jacs(x1, x2, q)
    names = ("plain_jacfwd", "plain_jacrev", "new_jacfwd", "new_jacrev")
    rows = {}
    for tag in dict.fromkeys(tags):
        m = np.array([t == tag for t in tags])
        rows[tag] = {"n": int(m.sum())}
        for nm, J in zip(names, (Jpf, Jpr, Jnf, Jnr)):
            d, rel, ulp = _err(J[m], R[m])
            rows[tag][nm] = {
                "abs": float(np.nanmax(d)),
                "rel": float(np.nanmax(rel)),
                "ulp": float(np.nanmax(ulp)),
                "nonfinite": int((~np.isfinite(J[m])).any((1, 2)).sum()),
            }
    # cross-check the reference against Keeton's integrals (independent) at 40 points
    sel = rng.choice(len(pts), 40, replace=False)
    with Pool(NPROC) as pool:
        K = np.array(
            pool.starmap(NJ.jac_keeton_mp, [(pts[i][0], pts[i][1], pts[i][2]) for i in sel])
        )
    kd = np.abs(K - R[sel]).reshape(40, -1).max(1) / np.abs(R[sel]).reshape(40, -1).max(1)
    # representative lens: cluster NFW 1e15 (kappa_s 0.175, q 0.695, distance ratio 1): det A and mu errors next to a focus
    ks, ql = 0.17542, 0.69476
    e = math.sqrt((1 - ql) * (1 + ql))
    lp = []
    for dl in (0.0, 1e-16, 1e-14, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2):
        for k in range(8 if dl > 0 else 1):
            th = 2 * math.pi * k / 8 + 0.3
            lp.append((e + dl * math.cos(th), dl * math.sin(th), ql, dl))
    with Pool(NPROC) as pool:
        RL = np.array(pool.map(_ref, [p[:3] for p in lp]))
    lx1 = np.array([p[0] for p in lp])
    lx2 = np.array([p[1] for p in lp])
    lq = np.array([p[2] for p in lp])
    Lpf, _, Lnf, _ = _jacs(lx1, lx2, lq)
    det = lambda J: (
        (1 - ks * J[:, 0, 0]) * (1 - ks * J[:, 1, 1]) - ks * J[:, 0, 1] * ks * J[:, 1, 0]
    )
    dref = det(RL)
    lens = []
    for dl in dict.fromkeys(p[3] for p in lp):
        m = np.array([p[3] == dl for p in lp])
        lens.append(
            {
                "dist_focus_rs": dl,
                "det_ref_range": [float(dref[m].min()), float(dref[m].max())],
                "plain_det_abs_err": float(np.abs(det(Lpf[m]) - dref[m]).max()),
                "plain_mu_rel_err": float(
                    (np.abs(det(Lpf[m]) - dref[m]) / np.abs(det(Lpf[m]))).max()
                ),
                "new_det_abs_err": float(np.abs(det(Lnf[m]) - dref[m]).max()),
                "new_mu_rel_err": float(
                    (np.abs(det(Lnf[m]) - dref[m]) / np.abs(det(Lnf[m]))).max()
                ),
            }
        )
    out = {
        "n_points": len(pts),
        "by_tag": rows,
        "reference_vs_keeton_rel_max": float(kd.max()),
        "lens_cluster_1e15": lens,
        "seconds": time.time() - t0,
    }
    (OUT / "jac_measure.json").write_text(json.dumps(out, indent=1))
    _log(f"reference vs Keeton integrals (40 points): max rel {kd.max():.2e}")
    _log(
        f"{'tag':16s} {'n':>4s} | plain jacfwd abs / rel | plain jacrev rel | new jacfwd rel (ulp) | new jacrev rel"
    )
    for tag, r in rows.items():
        _log(
            f"{tag:16s} {r['n']:4d} | {r['plain_jacfwd']['abs']:.1e} / {r['plain_jacfwd']['rel']:.1e} | "
            f"{r['plain_jacrev']['rel']:.1e} | {r['new_jacfwd']['rel']:.1e} ({r['new_jacfwd']['ulp']:.1f}) | "
            f"{r['new_jacrev']['rel']:.1e}  nonfinite plain {r['plain_jacfwd']['nonfinite']} new {r['new_jacfwd']['nonfinite']}"
        )
    for L in lens:
        _log(
            f"lens: focus dist {L['dist_focus_rs']:g} r_s det {L['det_ref_range'][0]:.4f}..{L['det_ref_range'][1]:.4f}: "
            f"plain det err {L['plain_det_abs_err']:.1e} (mu rel {L['plain_mu_rel_err']:.1e}); new {L['new_det_abs_err']:.1e} "
            f"({L['new_mu_rel_err']:.1e})"
        )


def run_transforms():
    """jit, vmap, jacfwd = jacrev, a further derivative in every profile parameter (finite), centre and focus."""
    import jax
    import jax.numpy as jnp
    import nfw_elliptical_jac as NJ

    q = 0.5
    e = math.sqrt(0.75)
    X = jnp.array(
        [
            [0.0, e],
            [0.0, -e],
            [0.0, 0.0],
            [1e-9, e + 1e-13],
            [0.3, 0.4],
            [1e-200, 3e-201],
            [200.0, -100.0],
        ]
    )
    c, qa, ph, ks, rs = (
        jnp.array([[0.0, 0.0]]),
        jnp.array([q]),
        jnp.array([0.0]),
        jnp.array([0.3]),
        jnp.array([1.0]),
    )
    a = lambda x, c, qa, ph, ks, rs: NJ.nfw_defl_j(c, qa, ph, ks, rs, x[None])[0, 0]
    Jf = jax.jit(jax.vmap(jax.jacfwd(a), in_axes=(0, None, None, None, None, None)))(
        X, c, qa, ph, ks, rs
    )
    Jr = jax.jit(jax.vmap(jax.jacrev(a), in_axes=(0, None, None, None, None, None)))(
        X, c, qa, ph, ks, rs
    )

    # model gradient of a Jacobian-based scalar (det A at each point) w.r.t. every parameter
    def detsum(c, qa, ph, ks, rs):
        J = jax.vmap(jax.jacfwd(a), in_axes=(0, None, None, None, None, None))(X, c, qa, ph, ks, rs)
        A = jnp.eye(2)[None] - J
        return (A[:, 0, 0] * A[:, 1, 1] - A[:, 0, 1] * A[:, 1, 0]).sum()

    G = jax.jit(jax.grad(detsum, argnums=(0, 1, 2, 3, 4)))(c, qa, ph, ks, rs)
    H = jax.jit(jax.vmap(jax.hessian(a), in_axes=(0, None, None, None, None, None)))(
        X, c, qa, ph, ks, rs
    )
    out = {
        "jacfwd_finite": bool(np.isfinite(np.asarray(Jf)).all()),
        "jacrev_finite": bool(np.isfinite(np.asarray(Jr)).all()),
        "jacfwd_eq_jacrev_max_diff": float(np.abs(np.asarray(Jf) - np.asarray(Jr)).max()),
        "param_grad_of_det_finite": bool(all(np.isfinite(np.asarray(g)).all() for g in G)),
        "hessian_finite": bool(np.isfinite(np.asarray(H)).all()),
        "centre_mu": float(1.0 / np.linalg.det(np.eye(2) - np.asarray(Jf)[2])),
        "points": np.asarray(X).tolist(),
    }
    (OUT / "jac_transforms.json").write_text(json.dumps(out, indent=1))
    _log(json.dumps(out, indent=1))


def property_points(rng, n):
    pts = []
    kinds = rng.choice(5, n, p=[0.02, 0.38, 0.2, 0.2, 0.2])
    for k in kinds:
        u = rng.uniform()
        q = math.exp(rng.uniform(math.log(0.2), 0.0)) if k != 3 else 1 - 10 ** rng.uniform(-7, -2)
        e = math.sqrt((1 - q) * (1 + q))
        th = rng.uniform(0, 2 * math.pi)
        s = 1.0 if rng.uniform() < 0.5 else -1.0
        if k == 0:  # exact floating-point focus
            pts.append((s * e, 0.0, q, "focus_exact"))
            continue
        if k == 1:  # 1e-16 .. 1e-1 r_s from a focus
            dl = 10 ** rng.uniform(-16, -1)
            pts.append((s * e + dl * math.cos(th), dl * math.sin(th), q, "focus"))
            continue
        if k == 2:  # centre 1e-14 .. 1e-2 r_s (10 % at 1e-79 .. 1e-14)
            r = 10 ** (rng.uniform(-14, -2) if u > 0.1 else rng.uniform(-79, -14))
            pts.append((r * math.cos(th), r * math.sin(th), q, "centre"))
            continue
        if k == 3:  # q -> 1: r 0.01 e .. 10 e and the foci
            if u < 0.5:
                r = e * 10 ** rng.uniform(-2, 1)
                pts.append((r * math.cos(th), r * math.sin(th), q, "q_to_1"))
            else:
                dl = e * 10 ** rng.uniform(-14, 0)
                pts.append((s * e + dl * math.cos(th), dl * math.sin(th), q, "q_to_1_focus"))
            continue
        r = 10 ** rng.uniform(-3, 3)
        pts.append((r * math.cos(th), r * math.sin(th), q, "generic"))
    return pts


def run_property(seed, n):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    pts = property_points(rng, n)
    with Pool(NPROC) as pool:
        R = np.array(pool.map(_ref, [p[:3] for p in pts], chunksize=256))
    x1 = np.array([p[0] for p in pts])
    x2 = np.array([p[1] for p in pts])
    q = np.array([p[2] for p in pts])
    tags = np.array([p[3] for p in pts])
    out = {"seed": seed, "n": n, "tol_ulp": TOL_ULP, "by_kind": {}}
    Jpf, Jpr, Jnf, Jnr = [], [], [], []
    for i in range(0, n, 20000):
        a = _jacs(x1[i : i + 20000], x2[i : i + 20000], q[i : i + 20000])
        for L, v in zip((Jpf, Jpr, Jnf, Jnr), a):
            L.append(v)
    Jpf, Jpr, Jnf, Jnr = (np.concatenate(v) for v in (Jpf, Jpr, Jnf, Jnr))
    viol_total = 0
    for k in sorted(set(tags)):
        m = tags == k
        rec = {"n": int(m.sum())}
        for nm, J in (("new_jacfwd", Jnf), ("new_jacrev", Jnr), ("plain_jacfwd", Jpf)):
            d, rel, ulp = _err(J[m], R[m])
            fin = np.isfinite(J[m]).all((1, 2))
            v = int(((ulp > TOL_ULP) | ~fin).sum())
            rec[nm] = {
                "violations": v,
                "ulp_max": float(np.nanmax(ulp)),
                "ulp_median": float(np.nanmedian(ulp)),
                "rel_max": float(np.nanmax(rel)),
                "nonfinite": int((~fin).sum()),
            }
            if nm.startswith("new"):
                viol_total += v
        out["by_kind"][k] = rec
    out["violations_new"] = viol_total
    out["seconds"] = time.time() - t0
    (OUT / f"jac_property_{seed}.json").write_text(json.dumps(out, indent=1))
    _log(json.dumps(out, indent=1))


def run_recheck():
    """Values unchanged: recompute the kernel at every deflection.json point (stored mpmath references) and compare the
    error with the stored one bit for bit (NumPy, JAX, and nfw_frame_j)."""
    import jax.numpy as jnp
    import nfw_elliptical as NE
    import nfw_elliptical_jac as NJ

    d = json.loads((OUT / "deflection.json").read_text())["rows"]
    x1 = np.array([r["x1"] for r in d])
    x2 = np.array([r["x2"] for r in d])
    q = np.array([r["q"] for r in d])
    ref = np.array([r["ref"] for r in d])
    ax, ay = NE.nfw_frame(x1, x2, q, xp=np)
    jx, jy = NE.nfw_frame(jnp.asarray(x1), jnp.asarray(x2), jnp.asarray(q), xp=jnp)
    kx, ky = NJ.nfw_frame_j(jnp.asarray(x1), jnp.asarray(x2), jnp.asarray(q))
    e_np = np.hypot(ax - ref[:, 0], ay - ref[:, 1])
    e_j = np.hypot(np.asarray(jx) - ref[:, 0], np.asarray(jy) - ref[:, 1])
    out = {
        "n": len(d),
        "numpy_bit_identical": int((e_np == np.array([r["err"] for r in d])).sum()),
        "jax_bit_identical": int((e_j == np.array([r["err_jax"] for r in d])).sum()),
        "frame_j_equals_jax_kernel": int(
            ((np.asarray(kx) == np.asarray(jx)) & (np.asarray(ky) == np.asarray(jy))).sum()
        ),
        "numpy_max_abs_change": float(np.abs(e_np - np.array([r["err"] for r in d])).max()),
    }
    (OUT / "jac_recheck_values.json").write_text(json.dumps(out, indent=1))
    _log(json.dumps(out, indent=1))


if __name__ == "__main__":
    w = sys.argv[1]
    if w == "measure":
        run_measure()
    elif w == "transforms":
        run_transforms()
    elif w == "property":
        run_property(int(sys.argv[2]), int(sys.argv[3]))
    elif w == "recheck":
        run_recheck()
