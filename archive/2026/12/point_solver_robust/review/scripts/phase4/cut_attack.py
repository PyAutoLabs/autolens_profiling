"""Adversarial planted-root test of the member-centre (cut) test, the shipped phase-3/4 path:
excluded = radial test (SIS, zero-core dPIE, SIE radial pre-test) OR hierarchical SIE directional test (sie_refine 4).

A root x is planted in each cell (uniform, or within 1e-9"-1e-2" of the zero-core centre when the cell contains it),
beta = beta(x) with the model's own deflection (backend B = the library to round-off). Any excluded cell is a
VIOLATION. Configurations the property test (test_cut_jax.py) does not generate: two zero-core centres closer than a
cell, an SIE p with q 0.05-0.2, SIE + SIE nearby, large shear, distance ratio 0.05-3, zero-core dPIE with rs smaller
than the cell, level-0 cell sizes (up to 2"), the nearest centre a tiny SIS with a heavy member just beyond it.

usage: python cut_attack.py [--cells 3000]
"""
import argparse
import math
import time

import numpy as np

import jax
import jax.numpy as jnp
from common import SJ, params_of, tables
from faint_attack import sie, sis, dp0, dpc, shear, make_cells, rng  # noqa (faint_attack parses argv: pass none)

ap = argparse.ArgumentParser()
ap.add_argument("--cells", type=int, default=3000)
a, _ = ap.parse_known_args()
BND = SJ.Bounds(tables(), mode="jax", repaired=True)


@jax.jit
def run_cut(params, V, beta, ratio):
    sing = SJ.singular_setup(params, BND, {})
    g = V.mean(1)
    sel = SJ.sing_select(sing, g)
    s = jnp.sqrt(((V[:, 0] - V[:, 1]) ** 2).sum(-1))
    T = V - ratio * SJ.defl_B(params, V.reshape(-1, 2)).reshape(V.shape)
    tot, nz, tr, nr = BND.eps_parts(params, {}, g, V, s, excl=sel["excl"])
    dfp = BND.delta_fp(params, {}, 62.0, ratio, 8)

    def one(Vi, Ti, gi, si, b, tri, nri, sl, **kw):
        return SJ.cut_exclude(params, sing, jax.tree_util.tree_map(lambda q: q[None], sl), Vi[None], Ti[None], gi[None],
                              si, b, ratio, dfp, tri[None], nri[None], **kw)[0]
    args = (V, T, g, s, beta, tr, nr, sel)
    ex_r = jax.vmap(lambda *z: one(*z, skip_sie=True))(*args)
    ex_h = jax.vmap(lambda *z: one(*z, sie_refine=4))(*args)
    return ex_r | ex_h, sel["code"]


@jax.jit
def newton_batch(params, X0, BB, ratio):
    def one(x, b):
        F = lambda z: z - ratio * SJ.defl_B(params, z[None])[0] - b

        def body(_, x):
            J = jax.jacfwd(F)(x)
            dx = -jnp.linalg.solve(J, F(x))
            L = jnp.sqrt((dx * dx).sum())
            xn = x + dx * jnp.minimum(1.0, 0.05 / jnp.maximum(L, 1e-300))
            return jnp.where(jnp.all(jnp.isfinite(xn)), xn, x)
        x = jax.lax.fori_loop(0, 40, body, x)
        return x, jnp.sqrt((F(x) ** 2).sum())
    return jax.vmap(one)(X0, BB)


def planted(V, centres):
    n = len(V)
    x = np.einsum("nk,nkd->nd", rng.dirichlet([1, 1, 1], n), V)
    for c in centres:
        rr = 10 ** rng.uniform(-9, -2, n)
        tt = rng.uniform(0, 2 * np.pi, n)
        xn = np.asarray(c) + rr[:, None] * np.stack([np.sin(tt), np.cos(tt)], 1)
        a_, b_, c_ = V[:, 0], V[:, 1], V[:, 2]
        cr = lambda u, v: (v[:, 0] - u[:, 0]) * (xn[:, 1] - u[:, 1]) - (v[:, 1] - u[:, 1]) * (xn[:, 0] - u[:, 0])
        s1, s2, s3 = cr(a_, b_), cr(b_, c_), cr(c_, a_)
        ins = ((s1 >= 0) & (s2 >= 0) & (s3 >= 0)) | ((s1 <= 0) & (s2 <= 0) & (s3 <= 0))
        pick = ins & (rng.uniform(size=n) < 0.5)
        x[pick] = xn[pick]
    return x


def check(name, profs, ratio, centres, n, smin, smax, gap_lo, gap_hi):
    params = params_of(profs)
    V = np.concatenate([make_cells(c, n // len(centres), smin, smax, gap_lo, gap_hi, 0.3) for c in centres])
    x = planted(V, centres)
    beta = np.asarray(jnp.asarray(x) - ratio * SJ.defl_B(params, jnp.asarray(x)))
    fin = np.all(np.isfinite(beta), 1)
    V, x, beta = V[fin], x[fin], beta[fin]
    ex, code = [np.asarray(v) for v in run_cut(params, jnp.asarray(V), jnp.asarray(beta), ratio)]
    nv = int(ex.sum())
    # control: the same cells with beta moved 0.05-1" away (no planted root): how many does the test exclude?
    off = 10 ** rng.uniform(math.log10(0.05), 0, len(V))[:, None] * np.stack([np.sin(t := rng.uniform(0, 6.3, len(V))), np.cos(t)], 1)
    exc = np.asarray(run_cut(params, jnp.asarray(V), jnp.asarray(beta + off), ratio)[0])
    # dense search in the control-excluded cells (up to 300), batched: any root of the moved beta inside such a cell?
    LAMd = np.array([(1 - i / 20 - j / 20, i / 20, j / 20) for i in range(21) for j in range(21 - i)])
    idx = np.nonzero(exc)[0][:300]
    nroot = 0
    if len(idx):
        P = np.einsum("pk,nkd->npd", LAMd, V[idx])                       # (n, 231, 2)
        bb = beta[idx] + off[idx]
        bp = np.asarray(jnp.asarray(P.reshape(-1, 2)) - ratio * SJ.defl_B(params, jnp.asarray(P.reshape(-1, 2)))).reshape(P.shape)
        best = np.argsort(np.hypot(*(bp - bb[:, None]).transpose(2, 0, 1)), axis=1)[:, :6]
        X0 = np.take_along_axis(P, best[..., None], 1).reshape(-1, 2)
        BB = np.repeat(bb, 6, 0)
        xr, rr = newton_batch(params, jnp.asarray(X0), jnp.asarray(BB), ratio)
        xr, rr = np.asarray(xr).reshape(len(idx), 6, 2), np.asarray(rr).reshape(len(idx), 6)
        for k, i in enumerate(idx):
            for xx, r_ in zip(xr[k], rr[k]):
                if r_ < 1e-9:
                    a_, b_, c_ = V[i]
                    cr = lambda u, v: (v[0] - u[0]) * (xx[1] - u[1]) - (v[1] - u[1]) * (xx[0] - u[0])
                    s1, s2, s3 = cr(a_, b_), cr(b_, c_), cr(c_, a_)
                    if (s1 >= 0 and s2 >= 0 and s3 >= 0) or (s1 <= 0 and s2 <= 0 and s3 <= 0):
                        nroot += 1
                        print("    ROOT IN EXCLUDED CELL", V[i].tolist(), xx.tolist())
                        break
    print(f"{name:62s} cells {len(V):5d}  violations (excluded with a planted root) {nv}; control (beta moved 0.05-1\") "
          f"excluded {int(exc.sum())}, dense search found roots in {nroot} of {min(300, int(exc.sum()))}", flush=True)
    for i in np.nonzero(ex)[0][:3]:
        print(f"    example: code {code[i]} cell {V[i].tolist()} root {x[i].tolist()}")
    return len(V), nv


def configs():
    host_c = [dpc((0, 0), 18.0, 3.0, 150.0), shear(0.05, 0.02)]
    c1 = np.array([10.0, 4.0])
    out = []
    for sep in (1e-3, 5e-3, 0.03):
        out.append((f"two zero-core dPIE {sep:g}\" apart", host_c + [dp0(c1, 0.5, 5.0), dp0(c1 + [sep, 0], 0.3, 5.0)], 0.8, [c1, c1 + [sep, 0]]))
        out.append((f"SIS + zero-core dPIE {sep:g}\" apart", host_c + [sis(c1, 0.5), dp0(c1 + [0, sep], 0.3, 5.0)], 0.8, [c1, c1 + [0, sep]]))
        out.append((f"SIE q0.3 + SIS {sep:g}\" apart", host_c + [sie(c1, 0.8, 0.3, 40), sis(c1 + [sep, sep], 0.2)], 0.8, [c1, c1 + [sep, sep]]))
    for q in (0.05, 0.1, 0.2):
        out.append((f"SIE p q {q:g} b 1.2 + shear 0.1", [sie((0, 0), 1.2, q, 35), shear(0.1, -0.05)], 0.9, [np.zeros(2)]))
        out.append((f"cluster member SIE q {q:g} b 0.5", host_c + [sie(c1, 0.5, q, 70)], 0.7, [c1]))
    out.append(("SIE q 0.999995 (series branch)", [sie((0, 0), 1.2, 0.999995, 35), shear(0.1, -0.05)], 0.9, [np.zeros(2)]))
    out.append(("two SIEs 0.01\" apart", host_c + [sie(c1, 0.6, 0.4, 10), sie(c1 + [0.01, 0], 0.4, 0.5, 100)], 0.8, [c1, c1 + [0.01, 0]]))
    for g in (0.3, 0.6):
        out.append((f"galaxy SIE + shear {g:g} + SIS", [sie((0, 0), 1.0, 0.7, 10), shear(g, 0.0), sis((0.9, 0.5), 0.05)], 1.0, [np.zeros(2), np.array([0.9, 0.5])]))
    for r in (0.05, 0.3, 1.7, 3.0):
        out.append((f"ratio {r:g}: cluster + SIS + dPIE0 + SIE members", host_c + [sis(c1, 0.3), dp0(c1 + [2, 1], 0.4, 4.0), sie(c1 + [-2, 1], 0.6, 0.5, 20)], r,
                    [c1, c1 + [2, 1], c1 + [-2, 1]]))
    for rs in (1e-3, 0.01):
        out.append((f"zero-core dPIE rs {rs:g}", host_c + [dp0(c1, 0.3, rs)], 0.9, [c1]))
    for off in (0.003, 0.03):
        out.append((f"tiny SIS nearest, heavy dPIE0 at {off:g}\"", host_c + [sis(c1, 1e-4), dp0(c1 + [off, 0], 1.0, 5.0)], 0.9, [c1]))
    return out


if __name__ == "__main__":
    t0 = time.time()
    N = V_ = 0
    for name, profs, ratio, centres in configs():
        for smin, smax, gl, gh in ((1e-3, 0.05, 1e-5, 0.05), (0.05, 2.0, 1e-3, 2.0)):
            n, v = check(f"{name} [s {smin:g}-{smax:g}]", profs, ratio, centres, a.cells, smin, smax, gl, gh)
            N += n; V_ += v
    print(f"TOTAL cells {N}, violations {V_} ({time.time() - t0:.0f}s)")
