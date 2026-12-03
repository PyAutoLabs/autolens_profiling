"""Tests of the elliptical-NFW kernel and bounds (2026-12-02). Writes results/elliptical_nfw/*.json.

python test_nfw_elliptical.py deflection    # kernel vs mpmath (Keeton integral), library HK24, library CSE
python test_nfw_elliptical.py tables        # table check off the nodes (exact autodiff derivatives)
python test_nfw_elliptical.py property      # bound + noise vs true interpolation error on random triangles
python test_nfw_elliptical.py centre        # cells containing the centre are kept or bounded soundly
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import json
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = __import__("_paths").RESULTS / "elliptical_nfw"
OUT.mkdir(parents=True, exist_ok=True)
NPROC = 4


def _log(msg):
    print(msg, flush=True)


# ============================================================================ deflection
def _ref_job(args):
    import nfw_elliptical as NE

    x1, x2, q = args
    rx, ry = NE.nfw_frame_mp(x1, x2, q, dps=32, maxdegree=6)
    return float(rx), float(ry), float(rx - float(rx)), float(ry - float(ry))


def deflection_points(rng):
    pts = []  # (x1, x2, q, tag)
    qs_gen = list(np.exp(rng.uniform(math.log(0.2), math.log(0.999), 40))) + [
        0.2,
        0.999,
        0.9999,
        0.99999,
        1.0,
    ]
    for q in qs_gen:
        for _ in range(12):
            r = math.exp(rng.uniform(math.log(1e-12), math.log(1e3)))
            t = rng.uniform(0, 2 * math.pi)
            pts.append((r * math.cos(t), r * math.sin(t), float(q), "generic"))
    q_f = [0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999]
    for q in q_f:
        e = math.sqrt((1 - q) * (1 + q))
        for sgn in (1, -1):
            pts.append((sgn * e, 0.0, q, "focus_exact"))
            for dl in (1e-14, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-3):
                t = rng.uniform(0, 2 * math.pi)
                pts.append((sgn * e + dl * math.cos(t), dl * math.sin(t), q, f"focus_{dl:.0e}"))
    for q in q_f[::2] + [0.999]:
        for r in (1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3):
            for ang in (0.0, math.pi / 2, math.pi / 4):
                pts.append((r * math.cos(ang), r * math.sin(ang), q, "centre"))
        for r in (0.5, 0.99, 1.0, 1.01, 2.0, 10.0, 1e2, 1e3):
            for ang in (0.0, math.pi / 2):
                pts.append((r * math.cos(ang), r * math.sin(ang), q, "axis"))
    return pts


def run_deflection():
    import jax.numpy as jnp
    import nfw_elliptical as NE
    import autogalaxy as ag
    import autoarray as aa

    rng = np.random.default_rng(20261202)
    pts = deflection_points(rng)
    t0 = time.time()
    _log(
        f"deflection: {len(pts)} reference points (mpmath 32 digits, Keeton integral), {NPROC} processes"
    )
    with Pool(NPROC) as pool:
        ref = pool.map(_ref_job, [(p[0], p[1], p[2]) for p in pts], chunksize=4)
    _log(f"  references done in {time.time() - t0:.0f} s")
    ref = np.array([[r[0], r[1]] for r in ref])
    x1 = np.array([p[0] for p in pts])
    x2 = np.array([p[1] for p in pts])
    q = np.array([p[2] for p in pts])
    tags = [p[3] for p in pts]
    ax, ay = NE.nfw_frame(x1, x2, q, xp=np)
    jx, jy = NE.nfw_frame(jnp.asarray(x1), jnp.asarray(x2), jnp.asarray(q), xp=jnp)
    mine = np.stack([ax, ay], 1)
    mj = np.stack([np.asarray(jx), np.asarray(jy)], 1)
    # library HK24 (angle 0: ell_comps = (0, eps); centre 0, kappa_s 1, r_s 1) and CSE route
    lib = np.zeros_like(mine)
    cse = np.full_like(mine, np.nan)
    for qq in np.unique(q):
        m = q == qq
        eps = (1 - qq) / (1 + qq)
        prof = ag.mp.NFW(
            centre=(0.0, 0.0), ell_comps=(0.0, float(eps)), kappa_s=1.0, scale_radius=1.0
        )
        grid = aa.Grid2DIrregular(np.stack([x2[m], x1[m]], 1))
        with np.errstate(all="ignore"):
            v = np.asarray(prof.deflections_yx_2d_from(grid=grid))
        lib[m] = v[:, ::-1]
        try:
            with np.errstate(all="ignore"):
                vc = np.asarray(prof.deflections_2d_via_cse_from(grid=grid))
            cse[m] = vc[:, ::-1]
        except Exception as exc:  # noqa: BLE001
            _log(f"  CSE route failed at q {qq}: {exc}")
    nrm = np.maximum(np.hypot(ref[:, 0], ref[:, 1]), 1e-300)
    err = np.hypot(*(mine - ref).T)
    errj = np.hypot(*(mj - ref).T)
    errl = np.hypot(*(lib - ref).T)
    errc = np.hypot(*(cse - ref).T)
    groups = {}
    for name in sorted(set(t.split("_")[0] if not t.startswith("focus") else t for t in tags)):
        idx = np.array(
            [
                i
                for i, t in enumerate(tags)
                if (t == name or (not t.startswith("focus") and t.split("_")[0] == name))
            ]
        )
        if not len(idx):
            continue
        g = {
            "n": int(len(idx)),
            "kernel_np_abs": float(err[idx].max()),
            "kernel_np_rel": float((err[idx] / nrm[idx]).max()),
            "kernel_jax_abs": float(errj[idx].max()),
            "kernel_jax_rel": float((errj[idx] / nrm[idx]).max()),
            "library_abs": float(np.nanmax(np.where(np.isfinite(errl[idx]), errl[idx], np.inf))),
            "library_nonfinite": int((~np.isfinite(lib[idx]).all(1)).sum()),
            "library_rel": float(
                np.max(np.where(np.isfinite(errl[idx]), errl[idx] / nrm[idx], np.inf))
            ),
            "cse_rel_max": float(np.nanmax(errc[idx] / nrm[idx]))
            if np.isfinite(errc[idx]).any()
            else None,
            "cse_rel_median": float(np.nanmedian(errc[idx] / nrm[idx]))
            if np.isfinite(errc[idx]).any()
            else None,
        }
        groups[name] = g
    # noise model: |alpha_B - alpha_exact| <= NOISE_FACTOR eps A_max(q) (A_max = sup |alpha_unit|)
    out = {
        "n_points": len(pts),
        "groups": groups,
        "kernel_np_abs_max": float(err.max()),
        "kernel_np_rel_max": float((err / nrm).max()),
        "kernel_jax_abs_max": float(errj.max()),
        "kernel_jax_rel_max": float((errj / nrm).max()),
        "worst_kernel": {
            "x1": float(x1[err.argmax()]),
            "x2": float(x2[err.argmax()]),
            "q": float(q[err.argmax()]),
            "tag": tags[int(err.argmax())],
        },
        "kernel_abs_over_eps_max": float(err.max() / 2.220446049250313e-16),
        "q_range": [float(q.min()), float(q.max())],
        "seconds": time.time() - t0,
    }
    rows = [
        {
            "x1": float(a),
            "x2": float(b),
            "q": float(c),
            "tag": t,
            "ref": list(map(float, r)),
            "err": float(e),
            "err_jax": float(ej),
            "err_lib": float(el) if np.isfinite(el) else None,
            "err_cse": float(ec) if np.isfinite(ec) else None,
        }
        for a, b, c, t, r, e, ej, el, ec in zip(x1, x2, q, tags, ref, err, errj, errl, errc)
    ]
    (OUT / "deflection.json").write_text(json.dumps({"summary": out, "rows": rows}, indent=1))
    _log(json.dumps(out, indent=1))


# ============================================================================ tables
def _tables_job(args):
    import nfw_elliptical_bounds as NB

    seed, n = args
    rng = np.random.default_rng(seed)
    tab = NB.build_tables()
    T = {k: np.asarray(v) for k, v in tab.items()}
    lnq0 = math.log(T["nfwe_q"][0])
    dl = math.log(T["nfwe_q"][1]) - lnq0
    out = {
        "n": 0,
        "viol": {"m": 0, "l": 0, "a_up": 0, "a_dn": 0},
        "min_ratio": {"m": np.inf, "l": np.inf, "a_up": np.inf, "a_dn": np.inf},
        "worst": {},
    }
    nq = 40
    for _ in range(nq):
        u = rng.uniform()
        q = (
            1 - 10 ** rng.uniform(-6, -2)
            if u < 0.05
            else (1.0 if u < 0.07 else math.exp(rng.uniform(math.log(0.2), 0.0)))
        )
        iq = int(np.clip(math.floor((math.log(q) - lnq0) / dl), 0, len(T["nfwe_q"]) - 2))
        m = n // nq
        t = np.exp(rng.uniform(math.log(NB.T_LO), math.log(1e5), m))
        ph = rng.uniform(0, 2 * np.pi, m)
        e = math.sqrt((1 - q) * (1 + q))
        k_f = m // 10  # 10 % next to a focus (1e-12 .. 1e-1 r_s)
        if e > 0:
            dl_ = 10 ** rng.uniform(-12, -1, k_f)
            th = rng.uniform(0, 2 * np.pi, k_f)
            sgn = np.where(rng.uniform(size=k_f) < 0.5, -1.0, 1.0)
            fx, fy = sgn * e + dl_ * np.cos(th), dl_ * np.sin(th)
            t[:k_f] = np.hypot(fx, fy)
            ph[:k_f] = np.arctan2(fy, fx)
        pts = np.stack([t * np.sin(ph), t * np.cos(ph)], 1)
        M, L, A = NB.point_values(pts, q)
        k = np.clip(np.floor(np.log(t / NB.T_LO) / math.log(NB.T_RHO)), 0, NB.N_T - 1).astype(int)
        kc = np.clip(np.ceil(np.log(t / NB.T_LO) / math.log(NB.T_RHO)), 0, NB.N_T - 1).astype(int)
        tabv = {
            "m": T["nfwe_m"][iq][k],
            "l": T["nfwe_l"][iq][k],
            "a_up": T["nfwe_a_up"][iq][k],
            "a_dn": T["nfwe_a_dn"][iq][kc],
        }
        tru = {"m": M, "l": L, "a_up": A, "a_dn": A}
        for name in tabv:
            r = tabv[name] / np.maximum(tru[name], 1e-300)
            bad = ~np.isfinite(tru[name]) | (r < 1.0)
            out["viol"][name] += int(bad.sum())
            j = int(np.argmin(r))
            if r[j] < out["min_ratio"][name]:
                out["min_ratio"][name] = float(r[j])
                out["worst"][name] = {"q": q, "t": float(t[j]), "phi": float(ph[j])}
        out["n"] += m
    # a_dn below T_LO: |alpha_u| along rays from 1e-300 to T_LO <= a_dn(node 0)
    viol0, worst0 = 0, 0.0
    for _ in range(10):
        q = math.exp(rng.uniform(math.log(0.2), 0.0))
        iq = int(np.clip(math.floor((math.log(q) - lnq0) / dl), 0, len(T["nfwe_q"]) - 2))
        tt = np.exp(rng.uniform(math.log(1e-300), math.log(NB.T_LO), 400))
        ph = rng.uniform(0, 2 * np.pi, 400)
        ax, ay = NE_frame_np(tt * np.cos(ph), tt * np.sin(ph), q)
        r = np.hypot(ax, ay) / T["nfwe_a_dn"][iq][0]
        viol0 += int((r > 1).sum())
        worst0 = max(worst0, float(r.max()))
        # monotone along each ray
        tt2 = np.exp(np.linspace(math.log(1e-300), math.log(NB.T_LO), 600))
        for p_ in ph[:20]:
            ax, ay = NE_frame_np(tt2 * np.cos(p_), tt2 * np.sin(p_), q)
            a = np.hypot(ax, ay)
            viol0 += int((np.diff(a) < 0).sum())
    out["below_T_LO"] = {"violations": viol0, "max_ratio_alpha_over_adn0": worst0}
    return out


def NE_frame_np(x1, x2, q):
    import nfw_elliptical as NE

    return NE.nfw_frame(np.asarray(x1, float), np.asarray(x2, float), q, xp=np)


def run_tables():
    import nfw_elliptical_bounds as NB

    t0 = time.time()
    tab = NB.build_tables(log=_log)
    _log(
        f"tables ready ({float(tab['nfwe_build_s']):.0f} s to build), tail decreasing {bool(tab['nfwe_tail_decreasing'])}"
    )
    info = tab["nfwe_info"]
    with Pool(NPROC) as pool:
        res = pool.map(_tables_job, [(1000 + k, 40_000) for k in range(NPROC * 2)])
    tot = {
        "n": sum(r["n"] for r in res),
        "violations": {k: sum(r["viol"][k] for r in res) for k in res[0]["viol"]},
        "min_ratio": {k: min(r["min_ratio"][k] for r in res) for k in res[0]["min_ratio"]},
        "below_T_LO": {
            "violations": sum(r["below_T_LO"]["violations"] for r in res),
            "max_ratio": max(r["below_T_LO"]["max_ratio_alpha_over_adn0"] for r in res),
        },
        "worst": [r["worst"] for r in res],
        "build": {
            "seconds": float(tab["nfwe_build_s"]),
            "max_phi_log_ratio_M": float(info[:, 1].max()),
            "max_phi_log_ratio_L": float(info[:, 2].max()),
            "max_phi_log_ratio_A": float(info[:, 3].max()),
            "max_t_log_ratio": float(info[:, 4].max()),
            "tail_decreasing": bool(tab["nfwe_tail_decreasing"]),
            "N_Q": NB.N_Q,
            "N_T": NB.N_T,
            "N_PHI": NB.N_PHI,
            "T_LO": NB.T_LO,
            "T_HI": NB.T_HI,
            "T_RHO": NB.T_RHO,
        },
        "seconds": time.time() - t0,
    }
    (OUT / "tables_check.json").write_text(json.dumps(tot, indent=1))
    _log(json.dumps(tot, indent=1))


# ============================================================================ property test
def _rand_profile(rng, kind):
    u = rng.uniform()
    q = (
        1.0
        if u < 0.05
        else (
            1 - 10 ** rng.uniform(-5, -3)
            if u < 0.12
            else math.exp(rng.uniform(math.log(0.2), math.log(0.999)))
        )
    )
    return {
        "c": (float(rng.uniform(-30, 30)), float(rng.uniform(-30, 30))),
        "q": float(q),
        "phi": float(rng.uniform(0, 180)),
        "ks": float(10 ** rng.uniform(-1.5, 0)),
        "rs": float(10 ** rng.uniform(-0.3, 2.3)),
    }


def _property_job(args):
    import jax.numpy as jnp
    import nfw_elliptical as NE
    import nfw_elliptical_bounds as NB

    seed, n_prof, n_tri = args
    rng = np.random.default_rng(seed)
    B = NB.NfweBounds()
    # barycentric sample points (vertices excluded): a grid of 14 per edge + random
    g = []
    K = 14
    for i in range(K + 1):
        for j in range(K + 1 - i):
            g.append((i / K, j / K, 1 - i / K - j / K))
    W = np.array(g + [tuple(w) for w in rng.dirichlet((1, 1, 1), 60)])
    rows = []
    for _ in range(n_prof):
        pc = _rand_profile(rng, None)
        c = np.array(pc["c"])
        rs = pc["rs"]
        e = math.sqrt((1 - pc["q"]) * (1 + pc["q"]))
        ph = math.radians(pc["phi"])
        foci = [c + s * e * rs * np.array([math.sin(ph), math.cos(ph)]) for s in (1, -1)]
        side = rs * 10 ** rng.uniform(-4, math.log10(3), n_tri)
        mode = rng.choice(
            4, n_tri, p=[0.3, 0.2, 0.1, 0.4]
        )  # centre / focus / touching centre / random
        V = np.zeros((n_tri, 3, 2))
        kind = []
        for k in range(n_tri):
            s = side[k]
            th = rng.uniform(0, 2 * np.pi)
            tri = (
                np.array(
                    [
                        [math.sin(th + a), math.cos(th + a)]
                        for a in (0, 2 * np.pi / 3, 4 * np.pi / 3)
                    ]
                )
                * s
                / math.sqrt(3)
            )
            if mode[k] == 0:  # centre inside
                w = rng.dirichlet((1, 1, 1))
                anchor = c - w @ tri
                kind.append("centre")
            elif mode[k] == 1 and e > 0:  # focus inside
                f = foci[rng.integers(2)]
                w = rng.dirichlet((1, 1, 1))
                anchor = f - w @ tri
                kind.append("focus")
            elif mode[k] == 2:  # a vertex on the centre / on a focus
                pt = c if rng.uniform() < 0.5 or e == 0 else foci[rng.integers(2)]
                anchor = pt - tri[rng.integers(3)]
                kind.append("vertex_on_point")
            else:
                r = rs * 10 ** rng.uniform(-3, 1)
                t = rng.uniform(0, 2 * np.pi)
                anchor = c + r * np.array([math.sin(t), math.cos(t)])
                kind.append("random")
            V[k] = anchor + tri
        P = np.einsum("wk,nkd->nwd", W, V)  # (n, w, 2)
        f = lambda X: np.asarray(
            NE.nfw_defl(
                np.array([pc["c"]]),
                np.array([pc["q"]]),
                np.array([pc["phi"]]),
                np.array([pc["ks"]]),
                np.array([pc["rs"]]),
                X.reshape(-1, 2),
                xp=np,
            )[0]
        )
        aV = f(V).reshape(n_tri, 3, 2)
        aP = f(P).reshape(n_tri, len(W), 2)
        interp = np.einsum("wk,nkd->nwd", W, aV)
        err = np.hypot(*(aP - interp).transpose(2, 0, 1)).max(1)
        # bound, as the solver: d = max(|g - c| - R, 0), D = |g - c| + R, R circumradius, s side
        gc = V.mean(1)
        R = side / math.sqrt(3)
        dist = np.hypot(*(gc - c).T)
        d, D = np.maximum(dist - R, 0.0), dist + R
        p = {k_: jnp.asarray([pc[k_]]) for k_ in ("q", "ks", "rs", "phi")}
        p["c"] = jnp.asarray([pc["c"]])
        eps = np.asarray(
            B.eps(
                p,
                jnp.asarray(d[None]),
                jnp.asarray(D[None]),
                jnp.asarray(R[None]),
                jnp.asarray(side[None]),
            )
        )[0]
        xabs = 2 * float(np.hypot(*c)) + D
        nz = (
            float(np.asarray(B.noise(p))[0])
            + np.asarray(B.noise_input(p, jnp.asarray(d[None]), jnp.asarray(xabs[None])))[0]
        )
        # the measured error carries evaluation error at the sample point and at the vertices: <= 2 x (kernel noise)
        lhs = err
        rhs = eps + 2 * nz
        for k in range(n_tri):
            rows.append(
                (
                    pc["q"],
                    side[k] / rs,
                    kind[k],
                    float(lhs[k]),
                    float(eps[k]),
                    float(rhs[k]),
                    float(d[k] / rs),
                )
            )
    return rows


def run_property():
    t0 = time.time()
    n_prof, n_tri = int(os.environ.get("NFWE_NPROF", 50)), 1000
    with Pool(NPROC) as pool:
        res = pool.map(_property_job, [(5000 + k, n_prof, n_tri) for k in range(NPROC)])
    rows = [r for rr in res for r in rr]
    err = np.array([r[3] for r in rows])
    eps = np.array([r[4] for r in rows])
    rhs = np.array([r[5] for r in rows])
    kinds = np.array([r[2] for r in rows])
    viol = err > rhs
    pos = err > 1e-13 * np.maximum(eps, 1e-300)
    ratio = eps[pos & (err > 0)] / err[pos & (err > 0)]
    out = {
        "profiles": NPROC * n_prof,
        "triangles": len(rows),
        "violations": int(viol.sum()),
        "violations_bound_alone": int((err > eps).sum()),
        "by_kind": {
            k: {
                "n": int((kinds == k).sum()),
                "violations": int(viol[kinds == k].sum()),
                "ratio_median": float(
                    np.median(eps[(kinds == k) & (err > 0)] / err[(kinds == k) & (err > 0)])
                ),
                "ratio_min": float(
                    np.min(eps[(kinds == k) & (err > 0)] / err[(kinds == k) & (err > 0)])
                ),
            }
            for k in sorted(set(kinds))
        },
        "ratio_median": float(np.median(ratio)),
        "ratio_min": float(ratio.min()),
        "seconds": time.time() - t0,
    }
    if viol.any():
        out["worst_violations"] = [rows[i] for i in np.argsort(-(err - rhs))[:10]]
    (OUT / "property.json").write_text(json.dumps(out, indent=1))
    _log(json.dumps(out, indent=1))


# ============================================================================ centre cells
def _centre_job(args):
    import jax.numpy as jnp
    import nfw_elliptical as NE
    import nfw_elliptical_bounds as NB
    import solver_proto as sp

    seed, n_lens, n_cell = args
    rng = np.random.default_rng(seed)
    B = NB.NfweBounds()
    rows = []
    for _ in range(n_lens):
        pc = _rand_profile(rng, None)
        c = np.array(pc["c"])
        rs = pc["rs"]
        g1, g2 = rng.normal(0, 0.05, 2)
        ratio = float(rng.uniform(0.4, 1.0))
        p = {k_: jnp.asarray([pc[k_]]) for k_ in ("q", "ks", "rs", "phi")}
        p["c"] = jnp.asarray([pc["c"]])
        f_alpha = lambda X: np.asarray(
            NE.nfw_defl(
                np.array([pc["c"]]),
                np.array([pc["q"]]),
                np.array([pc["phi"]]),
                np.array([pc["ks"]]),
                np.array([pc["rs"]]),
                X.reshape(-1, 2),
                xp=np,
            )[0]
        )
        shear = lambda X: np.stack([g2 * X[:, 1] - g1 * X[:, 0], g1 * X[:, 1] + g2 * X[:, 0]], -1)
        trace = lambda X: X - ratio * (f_alpha(X) + shear(X))
        half = float(np.abs(c).max()) + 100.0
        amax = float(np.asarray(B.CA(p))[0]) + math.hypot(g1, g2) * 2 * half
        dfp = 4 * EPS_ * (2 + 4) * (half * 2 + ratio * amax + 1.0)
        a_nz = float(np.asarray(B.noise(p))[0])
        for k in range(n_cell):
            off = 0.0 if k % 7 == 0 else rs * 10 ** rng.uniform(-12, -1)
            t = rng.uniform(0, 2 * np.pi)
            xs = c + off * np.array([math.sin(t), math.cos(t)])
            beta = trace(xs[None])[0]
            s = max(4 * off, rs * 10 ** rng.uniform(-7, 0))
            th = rng.uniform(0, 2 * np.pi)
            tri = (
                np.array(
                    [
                        [math.sin(th + a), math.cos(th + a)]
                        for a in (0, 2 * np.pi / 3, 4 * np.pi / 3)
                    ]
                )
                * s
                / math.sqrt(3)
            )
            g = 0.5 * (c + xs) + rng.uniform(-1, 1, 2) * s / 20
            V = (g + tri)[None]
            T = trace(V.reshape(-1, 2)).reshape(1, 3, 2)
            R = s / math.sqrt(3)
            dist = float(np.hypot(*(g - c)))
            d, D = max(dist - R, 0.0), dist + R
            e = float(
                np.asarray(
                    B.eps(
                        p,
                        jnp.asarray([[d]]),
                        jnp.asarray([[D]]),
                        jnp.asarray([[R]]),
                        jnp.asarray([[s]]),
                    )
                )[0, 0]
            )
            xabs = 2 * float(np.hypot(*c)) + D
            nz = a_nz + float(
                np.asarray(B.noise_input(p, jnp.asarray([[d]]), jnp.asarray([[xabs]])))[0, 0]
            )
            eps_T = ratio * (e + nz) + dfp
            dd = float(sp.tri_distance(T, beta)[0])
            rows.append(
                {
                    "off_over_rs": off / rs,
                    "side_over_rs": s / rs,
                    "d": d,
                    "kept": bool(dd <= eps_T),
                    "dist": dd,
                    "eps_T": eps_T,
                    "centre_in_cell": bool(d == 0.0),
                    "q": pc["q"],
                }
            )
        # cells containing the centre, root elsewhere (no planted root in the cell): how often are they discarded?
        xs = c + rs * np.array([0.3, -0.2])
        beta = trace(xs[None])[0]
        for k in range(n_cell // 4):
            s = rs * 10 ** rng.uniform(-6, -1.5)
            th = rng.uniform(0, 2 * np.pi)
            tri = (
                np.array(
                    [
                        [math.sin(th + a), math.cos(th + a)]
                        for a in (0, 2 * np.pi / 3, 4 * np.pi / 3)
                    ]
                )
                * s
                / math.sqrt(3)
            )
            g = c + rng.uniform(-1, 1, 2) * s / 10
            V = (g + tri)[None]
            T = trace(V.reshape(-1, 2)).reshape(1, 3, 2)
            R = s / math.sqrt(3)
            dist = float(np.hypot(*(g - c)))
            d, D = max(dist - R, 0.0), dist + R
            e = float(
                np.asarray(
                    B.eps(
                        p,
                        jnp.asarray([[d]]),
                        jnp.asarray([[D]]),
                        jnp.asarray([[R]]),
                        jnp.asarray([[s]]),
                    )
                )[0, 0]
            )
            eps_T = ratio * (e + a_nz) + dfp
            dd = float(sp.tri_distance(T, beta)[0])
            rows.append(
                {
                    "off_over_rs": None,
                    "side_over_rs": s / rs,
                    "d": d,
                    "kept": bool(dd <= eps_T),
                    "dist": dd,
                    "eps_T": eps_T,
                    "centre_in_cell": True,
                    "q": pc["q"],
                    "no_root": True,
                }
            )
    return rows


EPS_ = 2.220446049250313e-16


def run_centre():
    t0 = time.time()
    with Pool(NPROC) as pool:
        res = pool.map(_centre_job, [(9000 + k, 30, 400) for k in range(NPROC)])
    rows = [r for rr in res for r in rr]
    planted = [r for r in rows if not r.get("no_root")]
    empty = [r for r in rows if r.get("no_root")]
    out = {
        "lenses": NPROC * 30,
        "cells_with_planted_root": len(planted),
        "of_which_contain_centre": sum(r["centre_in_cell"] for r in planted),
        "root_at_centre_exactly": sum(1 for r in planted if r["off_over_rs"] == 0.0),
        "WRONGLY_DISCARDED": sum(1 for r in planted if not r["kept"]),
        "empty_centre_cells": len(empty),
        "empty_centre_cells_discarded": sum(1 for r in empty if not r["kept"]),
        "empty_discarded_by_side": {},
        "seconds": time.time() - t0,
    }
    for lo, hi in ((1e-6, 1e-4), (1e-4, 1e-3), (1e-3, 1e-2), (1e-2, 0.04)):
        m = [r for r in empty if lo <= r["side_over_rs"] < hi]
        out["empty_discarded_by_side"][f"{lo:g}-{hi:g} r_s"] = [
            sum(1 for r in m if not r["kept"]),
            len(m),
        ]
    if out["WRONGLY_DISCARDED"]:
        out["examples"] = [r for r in planted if not r["kept"]][:10]
    (OUT / "centre_cells.json").write_text(json.dumps(out, indent=1))
    _log(json.dumps(out, indent=1))


# ============================================================================ NumPy reference solver, end to end
def run_numpy_solver():
    """Wiring check WITHOUT editing any solver file: solver_certified.solve_certified(lm, ..., lb=NB.lens_bounds_x(lm))
    on elliptical-NFW lenses (stable tracer), compared with brute-force dense Newton (nfw_elliptical_centre)."""
    import autolens as al
    import nfw_elliptical as NE
    import nfw_elliptical_bounds as NB
    import nfw_elliptical_centre as NC
    import solver_certified as SC
    from lensmap import LensMap

    t0 = time.time()
    rng = np.random.default_rng(31)
    specs = [
        (
            "galaxy_nfw+SIE",
            dict(ks=0.25, rs=8.0, ell=(0.1, 0.0)),
            dict(b=0.7, q=0.8, phi=10.0),
            5.0,
            0.4,
        ),
        ("galaxy_nfw_q0.45", dict(ks=0.3, rs=6.0, ell=(0.2, 0.25)), None, 5.0, 0.4),
        (
            "cluster_nfw+BCG",
            dict(ks=0.35, rs=40.0, ell=(0.15, 0.1)),
            dict(b=2.0, q=0.7, phi=30.0),
            60.0,
            2.0,
        ),
    ]
    rows = []
    for name, nf, sie, half, scale in specs:
        gal = dict(
            redshift=0.3,
            nfw=al.mp.NFW(
                centre=(0.0, 0.0), ell_comps=nf["ell"], kappa_s=nf["ks"], scale_radius=nf["rs"]
            ),
            shear=al.mp.ExternalShear(gamma_1=0.02, gamma_2=-0.01),
        )
        if sie:
            from autogalaxy import convert as conv

            ell = conv.ell_comps_from(axis_ratio=sie["q"], angle=sie["phi"])
            gal["bcg"] = al.mp.Isothermal(
                centre=(0.0, 0.0), ell_comps=ell, einstein_radius=sie["b"]
            )
        tracer = al.Tracer(galaxies=[al.Galaxy(**gal), al.Galaxy(redshift=1.0)])
        lm = LensMap(NB.stable_tracer_x(tracer), 1.0, name=name)
        lb = NB.lens_bounds_x(lm)
        pc = NE.params_of(gal["nfw"])
        comps = [{"kind": "nfw", **pc}, {"kind": "shear", "g1": 0.02, "g2": -0.01}]
        if sie:
            comps.append(
                {"kind": "sie", "c": (0.0, 0.0), "q": sie["q"], "phi": sie["phi"], "b": sie["b"]}
            )
        alpha = NC.make_model({"comps": comps})
        for k in range(4):
            r, t = (
                (0.3 * half / 5 if half < 10 else 6.0) * math.sqrt(rng.uniform()),
                rng.uniform(0, 2 * np.pi),
            )
            beta = np.array([r * math.sin(t), r * math.cos(t)])
            o = SC.solve_certified(
                lm,
                beta,
                {"origin": (0.0, 0.0), "size": 2 * half},
                SC.CertConfig(scale=scale, mode="full"),
                lb=lb,
            )
            roots, mu = NC.solve_brute(alpha, beta, half, half / 100, np.array(pc["c"]))
            bright = roots[np.abs(mu) > 0.1]
            got = np.array(
                [r_["position"] for r_ in o.get("roots", []) if abs(r_["mu"]) > 0.1]
            ).reshape(-1, 2)
            lost = sum(
                1
                for b in bright
                if not len(got) or np.hypot(*(got - b).T).min() > 1e-6 * max(1, half)
            )
            extra = sum(
                1
                for g_ in got
                if not len(bright) or np.hypot(*(bright - g_).T).min() > 1e-6 * max(1, half)
            )
            rows.append(
                {
                    "lens": name,
                    "beta": beta.tolist(),
                    "brute_bright": int(len(bright)),
                    "certified_bright": int(len(got)),
                    "lost": lost,
                    "extra": extra,
                    "refused": bool(o.get("refused")),
                    "n_unresolved": len(o.get("unresolved", [])),
                    "families": [list(f) for f in o.get("families", [])],
                    "flags": {k_: v for k_, v in o["flags"].items() if k_ != "overflow_at_cap"},
                    "central_brute": [float(np.hypot(*(rr - pc["c"]))) for rr in roots][:1],
                    "central_mu": [float(m) for m in mu][:1],
                }
            )
            _log(
                f"{name} beta {beta.round(3)}: brute {len(bright)} bright ({len(roots)} all), certified {len(got)}, lost {lost}, "
                f"extra {extra}, unresolved {rows[-1]['n_unresolved']}, refused {rows[-1]['refused']}"
            )
    out = {
        "problems": len(rows),
        "lost": sum(r["lost"] for r in rows),
        "extra": sum(r["extra"] for r in rows),
        "unresolved_problems": sum(1 for r in rows if r["n_unresolved"]),
        "refused": sum(r["refused"] for r in rows),
        "rows": rows,
        "seconds": time.time() - t0,
    }
    (OUT / "numpy_solver.json").write_text(json.dumps(out, indent=1, default=float))
    _log(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "deflection"
    {
        "deflection": run_deflection,
        "tables": run_tables,
        "property": run_property,
        "centre": run_centre,
        "numpy_solver": run_numpy_solver,
    }[what]()
