# RESEARCH PROTOTYPE (point_solver_robust, 2026-11-28 to 2026-12-03), not library code: kept because it is the
# code the evidence in results/cluster/image_plane/point_solver/ was produced with. The library version is
# al.CertifiedPointSolver (PyAutoLens#909). See scripts/cluster/image_plane/point_solver/README.md.
"""Phase 6 (2026-11-30): lower bound on the smallest eigenvalue of D alpha for one cored isothermal piece, used by the
"core" proven-faint test (solver_certified_jax.faint_core_cells).

Elliptical PIE piece (pie_elliptical.pie_frame, core c, axis ratio q, amplitude amp > 0)
-------------------------------------------------------------------------------------
alpha_c(x) = alpha_1(x / c), so D alpha_c(x) = D alpha_1(x / c) / c and, for |x - centre| <= D,
    lambda_min(D alpha_c(x)) >= amp g(q, D / c) / c,   g(q, t) <= inf_{|y| <= t} lambda_min(D alpha_1(y)).
D alpha_1 is the Hessian of the lensing potential, so it is symmetric; lambda_min is its smaller eigenvalue.
g is TABULATED (sampled minima with safety factors, the standard of every table in this project):
  nodes: the 161 q nodes of pie_elliptical (log-uniform 0.2 .. 1), t = 0 and log-uniform T_LO .. T_HI (ratio T_RHO),
  N_PHI position angles in the first quadrant (the profile is symmetric under x' -> -x', y' -> -y');
  exact derivatives (jax.jacfwd of the closed form); per (q, t) node the minimum over position angles divided by
  exp(max adjacent |log ratio| over position angle); cumulative minimum over t (inf over the disc); the result at
  node k is used for t <= t_k (lookup by CEILING index), divided by exp(2 max adjacent |log ratio| over t);
  per q interval min(two rows) / exp(|log ratio| between them), elementwise; / TABLE_SAFETY overall. A node whose
  sampled minimum is <= 0 (no positive lower bound) gives 0 for it and every larger t; t > T_HI gives 0.
Spherical dPIE (family "dpie", ra > 0): closed form (no table), see solver_certified_jax.faint_core_cells.
"""

from __future__ import annotations

import sys as _sys  # noqa: E402  (autolens_profiling: the harness folder holds _paths.py)

_sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import _paths  # noqa: E402,F401  (harness, prototype/ and _oracle on sys.path)

import math
import time
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

import pie_elliptical as PE  # noqa: E402

HERE = Path(__file__).resolve().parent
TABLE = __import__("_paths").RESULTS / "phase6" / "pie_lammin_table.npz"
T_LO, T_HI, T_RHO = 1e-3, 1e3, 1.01
N_T = int(math.ceil(math.log(T_HI / T_LO) / math.log(T_RHO))) + 2  # node 0 is t = 0
N_PHI = 361
TABLE_SAFETY = 1.01


def t_nodes():
    t = np.zeros(N_T)
    t[1:] = T_LO * T_RHO ** np.arange(N_T - 1)
    return t


def _alpha(pt, q):
    ay, ax = PE.pie_frame(pt[0], pt[1], q, 1.0, 1.0)
    return jnp.stack([ay, ax])


_J = jax.jit(jax.vmap(jax.jacfwd(_alpha), in_axes=(0, None)))


def lam_min(P, q):
    J = np.asarray(_J(jnp.asarray(P), float(q)))
    Js = 0.5 * (J + np.swapaxes(J, 1, 2))
    a = 0.5 * (Js[:, 0, 0] + Js[:, 1, 1])
    h = np.hypot(0.5 * (Js[:, 0, 0] - Js[:, 1, 1]), Js[:, 0, 1])
    return a - h, np.abs(J[:, 0, 1] - J[:, 1, 0])


def _row(q, t):
    phis = np.linspace(0.0, 0.5 * np.pi, N_PHI)
    tt, pp = np.meshgrid(t, phis, indexing="ij")
    P = np.stack([(tt * np.sin(pp)).ravel(), (tt * np.cos(pp)).ravel()], 1)
    lm, asym = lam_min(P, q)
    lm = lm.reshape(tt.shape)
    pos = lm > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        dl = np.abs(np.diff(np.log(np.where(pos, lm, 1.0)), axis=1))
    dl = np.where(pos[:, 1:] & pos[:, :-1], dl, 0.0)
    lr_phi = dl.max(1)
    v = np.where(pos.all(1), lm.min(1) / np.exp(lr_phi), 0.0)
    return v, float(lr_phi.max()), float(asym.max())


def build(path=TABLE, force=False, log=print):
    if path.exists() and not force:
        return dict(np.load(path))
    t0 = time.time()
    t = t_nodes()
    qs = PE.q_nodes()
    rows, info = [], []
    for k, q in enumerate(qs):
        v, lrp, asym = _row(q, t)
        cm = np.minimum.accumulate(v)  # inf over the disc |y| <= t_k (sampled)
        pos = cm > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            dl = np.abs(np.diff(np.log(np.where(pos, cm, 1.0))))
        lr_t = float(np.where(pos[1:] & pos[:-1], dl, 0.0).max())
        rows.append(np.where(pos, cm / math.exp(2 * lr_t), 0.0))
        info.append((q, lrp, lr_t, asym, float(v[0]), float(v.min())))
        if k % 20 == 0:
            log(
                f"  q {q:.4f}: g(0) {v[0]:.4g} (exact centre value 1/(1+q)... ), min over t {v.min():.3g}, phi lr {lrp:.4f}, "
                f"t lr {lr_t:.4f}, asym {asym:.1e} ({time.time() - t0:.0f} s)"
            )
    R = np.array(rows)
    with np.errstate(divide="ignore", invalid="ignore"):
        lr_q = np.abs(np.diff(np.log(np.where(R > 0, R, 1.0)), axis=0))
    lr_q = np.where((R[1:] > 0) & (R[:-1] > 0), lr_q, 0.0)
    tab = {
        "g": np.minimum(R[:-1], R[1:]) / np.exp(lr_q) / TABLE_SAFETY,
        "g_node": R,
        "q": qs,
        "t": t,
        "info": np.array(info),
        "build_s": np.array(time.time() - t0),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **tab)
    log(
        f"lammin table built in {time.time() - t0:.0f} s; min g over the table {tab['g'].min():.3g}"
    )
    return tab


class LamMin:
    """g(q, t) lookup (JAX): ceiling index in t (t <= node), q interval floor index; 0 beyond T_HI or q < Q_MIN."""

    def __init__(self, tab):
        self.g_np = np.asarray(tab["g"])
        self.lnq0 = float(np.log(tab["q"][0]))
        self.dlnq = float(np.log(tab["q"][1]) - np.log(tab["q"][0]))
        self.nq = len(tab["q"])

    def __call__(self, q, t):
        iq = jnp.clip(
            jnp.floor((jnp.log(jnp.maximum(q, 1e-300)) - self.lnq0) / self.dlnq), 0, self.nq - 2
        ).astype(jnp.int32)
        k = jnp.ceil(jnp.log(jnp.maximum(t, 1e-300) / T_LO) / math.log(T_RHO)) + 1
        k = jnp.where(t <= 0, 0, jnp.where(t <= T_LO, 1, k))
        ok = (t <= T_HI) & (q >= PE.Q_MIN * (1 - 1e-12)) & (q <= 1.0)
        v = jnp.asarray(self.g_np)[iq, jnp.clip(k, 0, N_T - 1).astype(jnp.int32)]
        return jnp.where(ok, v, 0.0)


# ============================================================================ |SIE - PIE| offset (cored member-centre test)
DELTA_TABLE = __import__("_paths").RESULTS / "phase6" / "pie_delta_table.npz"
D_LO, D_HI, D_RHO = 1e-3, 1e8, 1.01
N_D = int(math.ceil(math.log(D_HI / D_LO) / math.log(D_RHO))) + 2


def d_nodes():
    t = np.zeros(N_D)
    t[1:] = D_LO * D_RHO ** np.arange(N_D - 1)
    return t


def _offset(P, q):
    """|SIE_1(y) - PIE_1(y)| (unit amplitude, unit core) at points P (n,2) in the profile frame (y', x')."""
    import solver_certified_jax as SJ

    ay0, ax0 = SJ._sie_frame(jnp.asarray(P[:, 0]), jnp.asarray(P[:, 1]), q, 1.0)
    ay1, ax1 = PE.pie_frame(jnp.asarray(P[:, 0]), jnp.asarray(P[:, 1]), q, 1.0, 1.0)
    return np.hypot(np.asarray(ay0 - ay1), np.asarray(ax0 - ax1))


_dOff = None


def _grad_off(P, q):
    """|d/dy |SIE - PIE|| upper bound: ||D(SIE - PIE)|| (2-norm) at P (for the between-sample margin)."""
    global _dOff
    import solver_certified_jax as SJ

    if _dOff is None:

        def f(pt, q):
            a0 = jnp.stack(SJ._sie_frame(pt[0], pt[1], q, 1.0))
            a1 = jnp.stack(PE.pie_frame(pt[0], pt[1], q, 1.0, 1.0))
            return a0 - a1

        _dOff = jax.jit(jax.vmap(jax.jacfwd(f), in_axes=(0, None)))
    J = np.asarray(_dOff(jnp.asarray(P), float(q)))
    return np.sqrt((J**2).sum((1, 2)))  # Frobenius >= 2-norm


def build_delta(path=DELTA_TABLE, force=False, log=print):
    """delta(q, t) >= sup_{|y| >= t} |SIE_q(y) - PIE_q,1(y)| (unit amplitude): per q node, per t node the max over
    N_PHI position angles in the first quadrant PLUS the proven between-sample margin (max ||D offset|| on the node's
    circle, sampled, x 2) x (arc step t dphi / 2); reverse cumulative max over t (sup over |y| >= t, sampled radii) times
    exp(2 max adjacent |log ratio| over t) for the radii between nodes; per q interval max(two rows) exp(|log ratio|);
    x TABLE_SAFETY. Lookup by FLOOR index (node t_k <= t). Beyond D_HI the last node (decreasing ~ 1/t, checked)."""
    if path.exists() and not force:
        return dict(np.load(path))
    t0 = time.time()
    t = d_nodes()
    qs = PE.q_nodes()
    phis = np.linspace(0.0, 0.5 * np.pi, N_PHI)
    dphi = phis[1] - phis[0]
    rows, info = [], []
    for k, q in enumerate(qs):
        tt, pp = np.meshgrid(t, phis, indexing="ij")
        P = np.stack([(tt * np.sin(pp)).ravel(), (tt * np.cos(pp)).ravel()], 1)
        off = _offset(P, float(q)).reshape(tt.shape)
        gr = _grad_off(P, float(q)).reshape(tt.shape)
        v = off.max(1) + 2.0 * gr.max(1) * t * dphi / 2
        v = np.where(np.isfinite(v), v, np.inf)  # t = 0 (the centre): no finite bound, inf
        rc = np.maximum.accumulate(v[::-1])[::-1]
        pos = (rc > 0) & np.isfinite(rc)
        with np.errstate(divide="ignore", invalid="ignore"):
            dl = np.abs(np.diff(np.log(np.where(pos, rc, 1.0))))
        lr_t = float(np.where(pos[1:] & pos[:-1], dl, 0.0).max())
        tail_dec = bool(np.all(np.diff(v[-50:]) < 0))
        rows.append(rc * math.exp(2 * lr_t))
        info.append((q, lr_t, float(v[0]), float(v[-1]), tail_dec))
        if k % 40 == 0:
            log(
                f"  delta q {q:.4f}: delta(0) {rc[0]:.4g}, at t=10 {rc[np.searchsorted(t, 10.0)]:.4g}, at t=1e3 "
                f"{rc[np.searchsorted(t, 1e3)]:.4g}, t lr {lr_t:.4f}, tail decreasing {tail_dec} ({time.time() - t0:.0f} s)"
            )
    R = np.array(rows)
    with np.errstate(divide="ignore", invalid="ignore"):
        lr_q = np.abs(np.diff(np.log(np.where((R > 0) & np.isfinite(R), R, 1.0)), axis=0))
    tab = {
        "delta": np.maximum(R[:-1], R[1:]) * np.exp(lr_q) * TABLE_SAFETY,
        "delta_node": R,
        "q": qs,
        "t": t,
        "info": np.array(info),
        "build_s": np.array(time.time() - t0),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **tab)
    log(
        f"delta table built in {time.time() - t0:.0f} s; tails decreasing: {bool(np.array(info)[:, 4].all())}"
    )
    return tab


class Delta:
    """delta(q, t) lookup (JAX): floor index in t (node <= t), q interval floor index; inf if q < Q_MIN."""

    def __init__(self, tab):
        self.d_np = np.asarray(tab["delta"])
        self.lnq0 = float(np.log(tab["q"][0]))
        self.dlnq = float(np.log(tab["q"][1]) - np.log(tab["q"][0]))
        self.nq = len(tab["q"])

    def __call__(self, q, t):
        iq = jnp.clip(
            jnp.floor((jnp.log(jnp.maximum(q, 1e-300)) - self.lnq0) / self.dlnq), 0, self.nq - 2
        ).astype(jnp.int32)
        k = jnp.floor(jnp.log(jnp.maximum(t, 1e-300) / D_LO) / math.log(D_RHO)) + 1
        k = jnp.where(t < D_LO, 0, k)
        v = jnp.asarray(self.d_np)[iq, jnp.clip(k, 0, N_D - 1).astype(jnp.int32)]
        return jnp.where(q >= PE.Q_MIN * (1 - 1e-12), v, jnp.inf)


if __name__ == "__main__":
    import sys

    if "delta" in sys.argv:
        build_delta(force=True)
    else:
        build(force=True)
