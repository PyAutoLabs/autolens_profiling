"""Shared helpers for the phase-4 review scripts (read-only use of scripts/)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

import solver_certified_jax as SJ  # noqa: E402
import run_certified_jax as R  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

CFG = "K128_s0.01_ck_kn32_cc64_sr4_cr256_mf0.1_p4"
_TABLES = None


def tables():
    global _TABLES
    if _TABLES is None:
        _TABLES = SJ.build_tables()
    return _TABLES


def solver(field_, scale, cfg=CFG):
    K, s_stop, opts = R.parse_config(cfg)
    return SJ.CertifiedJax(field_, scale, s_stop=s_stop, K=K, backend="B", tables=tables(), **opts)


def params_of(profiles):
    return jax.tree_util.tree_map(jnp.asarray, SJ.params_from_profiles(profiles, xp=np))


def solve(cj, profiles, betas, ratios):
    params = params_of(profiles)
    model = {"params": params, "bdata": {}}
    info = {"n_profiles": len(profiles)}
    src = {"beta": jnp.asarray(np.asarray(betas, float).reshape(-1, 2)), "ratio": jnp.asarray(np.asarray(ratios, float).reshape(-1))}
    out = cj.solve(model, src, info)
    return jax.tree_util.tree_map(np.asarray, out)


def flagged(out, j):
    return bool(out["overflow"][j]) or int(out["n_unresolved"][j]) > 0


def images(out, j):
    return out["images"][j][out["image_valid"][j]]


def beta_of(params, X, ratio):
    X = jnp.asarray(np.asarray(X, float).reshape(-1, 2))
    return np.asarray(X - ratio * SJ.defl_B(params, X))


def absdet(params, X, ratio):
    X = jnp.asarray(np.asarray(X, float).reshape(-1, 2))

    def one(x):
        J = jax.jacfwd(lambda z: z - ratio * SJ.defl_B(params, z[None])[0])(x)
        return J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
    return np.asarray(jax.vmap(one)(X))


def newton_polish(params, x0, beta, ratio, n=60):
    """Plain Newton from many starts; returns (x, |F|, det)."""
    x0 = jnp.asarray(np.asarray(x0, float).reshape(-1, 2))
    beta = jnp.asarray(np.asarray(beta, float))

    def F(z):
        return z - ratio * SJ.defl_B(params, z[None])[0] - beta

    def one(x):
        def body(_, x):
            J = jax.jacfwd(F)(x)
            dx = -jnp.linalg.solve(J, F(x))
            L = jnp.sqrt((dx * dx).sum())
            dx = dx * jnp.minimum(1.0, 0.05 / jnp.maximum(L, 1e-300))
            xn = x + dx
            return jnp.where(jnp.all(jnp.isfinite(xn)), xn, x)
        x = jax.lax.fori_loop(0, n, body, x)
        J = jax.jacfwd(F)(x)
        return x, jnp.sqrt((F(x) ** 2).sum()), J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
    x, r, d = jax.vmap(one)(x0)
    return np.asarray(x), np.asarray(r), np.asarray(d)


def all_roots(params, beta, ratio, box, h=0.02, extra=None):
    """Brute-force roots: Newton from a dense lattice over box=(ymin,ymax,xmin,xmax) (+ extra starts), dedup 1e-7."""
    ys = np.arange(box[0], box[1] + h, h)
    xs = np.arange(box[2], box[3] + h, h)
    P = np.stack(np.meshgrid(ys, xs, indexing="ij"), -1).reshape(-1, 2)
    if extra is not None:
        P = np.concatenate([P, np.asarray(extra).reshape(-1, 2)])
    b = beta_of(params, P, ratio)
    res = np.hypot(*(b - beta).T)
    best = P[np.argsort(res)[:400]]
    x, r, d = newton_polish(params, best, beta, ratio)
    ok = r < 1e-9
    roots = []
    for xi, di in zip(x[ok], d[ok]):
        if not any(np.hypot(*(xi - q[0])) < 1e-7 for q in roots):
            roots.append((xi, 1.0 / di))
    return roots
