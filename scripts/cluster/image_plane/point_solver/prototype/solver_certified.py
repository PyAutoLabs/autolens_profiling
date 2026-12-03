# RESEARCH PROTOTYPE (point_solver_robust, 2026-11-28 to 2026-12-03), not library code: kept because it is the
# code the evidence in results/cluster/image_plane/point_solver/ was produced with. The library version is
# al.CertifiedPointSolver (PyAutoLens#909). See scripts/cluster/image_plane/point_solver/README.md.
"""Certified image finder: branch and bound with provable exclusion, then per-cell classification.

    solve_certified(problem_or_lensmap, beta_s, field, CertConfig(...), targets=None) -> dict

Exclusion (bounds.py). A triangle T (equilateral, side s, circumradius R = s/sqrt3, centroid g) is
discarded only if  dist(beta_s, straight-edged traced triangle) > eps_T, with
  eps_T = r_j sum_p [ eps_p(d_p, D_p, R, s) + max_vertex noise_p ] + delta_fp,
  d_p = max(|c_p - g| - R, 0), D_p = |c_p - g| + R  (T lies in its circumcircle),
eps_p = min(M_up(d) R^2/2, L_up(d) s, 2 A(d, D)) per bounds.py, noise_p the library deflection's
implementation error at the triangle's vertices (vertices lie on the circumcircle, so their distance
is >= | |c_p - g| - R |; computed exactly when that is < 1e-6"), delta_fp the fp64 error of the
summed trace. A non-finite traced vertex keeps the triangle. No padding ring, no cap on kept
triangles (a size guard aborts with a flag above ``max_search`` triangles; that is a refusal, not a
truncation). Levels run from ``scale`` until the side is <= ``precision``.

Classification of every final kept cell (all "finish" evaluations):
1. Cells are clustered (vertex-adjacent). Newton (solver_proto.newton_polish, FD Jacobian) from the
   cluster's best traced vertex; then a ball test on B(x0, rho), rho = max distance from x0 to the
   cluster's vertices. Ball test (Krawczyk / Newton-Kantorovich in norm form): with J0 the FD
   Jacobian at x0, A = J0^-1, K_B = r_j sum_p M_up_p(|x0 - c_p| - rho) (M bounds the Lipschitz
   constant of D alpha, bounds.py), e_J = sqrt2 (M_h h/2 + n/h) the FD error (h = min(1e-5, rho/10), n = noise),
   kappa = ||A|| (K_B rho + e_J): if kappa < 1 and ||A|| (|r0| + n) + kappa rho <= rho, then
   G(x) = x - A F(x) maps B into itself and contracts, so B holds exactly one root (of the exact
   model). Every cell inside B is "certified-unique" (it holds that root or nothing).
2. Clusters that fail: Newton from every cell centroid; one ball per distinct root sized to the cells
   that converged to it.
3. Cells still uncovered are subdivided 4-fold and re-tested by the exclusion rule, up to
   ``extra_levels`` times. A cell all of whose descendants are excluded is "certified-empty".
   What remains is "unresolved", reported with det(A) signs at its corners.
Output: certified roots (de-duplicated at 1e-6"), unresolved cells, per-level counts, evaluation
counts and flags (overflow_at_cap for 20/100/500, no_bound, multi_plane, ratio_inconsistent, aborted).

Contract: one massive lens plane, fp64, the field's step-0 lattice, profile families with a bound
in bounds.py; the root set is that of the exact analytic model (library noise is bounded).
"""

from __future__ import annotations

import sys as _sys  # noqa: E402  (autolens_profiling: the harness folder holds _paths.py)

_sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import _paths  # noqa: E402,F401  (harness, prototype/ and _oracle on sys.path)

import math
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from autoarray.structures.triangles.coordinate_array_np import CoordinateArrayTrianglesNp

import bounds as B
import solver_proto as sp

EPS = B.EPS
SQRT3 = math.sqrt(3.0)
FD_H = 1e-5
DEDUP = 1e-6
CAPS = (20, 100, 500)


@dataclass
class CertConfig:
    scale: float = 1.0
    precision: float = 0.001
    mode: str = "full"  # exclusion bound: full | c2 (no osc) | c2c0 | pointwise (no envelope)
    extra_levels: int = 10
    offset: tuple = (
        0.0,
        0.0,
    )  # lattice offset (dy, dx) in units of scale; nonzero pads the field by one scale
    mu_threshold: float = 0.1
    max_search: int = 3_000_000  # size guard: abort (flag) instead of truncating
    classify: bool = True
    name: str = ""
    input_noise: bool = (
        True  # phase 6 (2026-11-30): the ball test's point noise includes the rounding of x - c
    )
    # (L_up(|x - c| - shrink) 8 eps (|x| + |c| + shrink) per profile) for the existing
    # families (the elliptical "pie" pieces already carry it in their noise).
    # False = the phase-5 ball test
    field_box: bool = (
        True  # phase 5 (2026-11-30, review finding 1): step-0 lattice over the field padded by one
    )
    # scale (asserted to cover the box); images returned only inside the box.
    # False = the phase-1..4 lattice (zig-zag edges leave ~1 % of the box uncovered)

    def label(self):
        return self.name or f"CERT_{self.mode}_s{self.scale:g}" + (
            "" if self.offset == (0.0, 0.0) else f"_off{self.offset[0]:g},{self.offset[1]:g}"
        )


# ----------------------------------------------------------------------------- stacked bounds
def _stack(pbs):
    """Stack ProfileBounds of one kind/table into one with (k,1) arrays (methods broadcast)."""
    p0 = pbs[0]
    col = lambda v: np.asarray(v, float).reshape(-1, 1)
    C = {}
    for key in p0.C:
        vals = [pb.C[key] for pb in pbs]
        C[key] = (
            col(vals)
            if all(isinstance(v, (int, float)) and v is not None for v in vals)
            else vals[0]
        )
    st = B.ProfileBound(
        p0.cls,
        p0.family,
        p0.status,
        np.asarray([pb.centre for pb in pbs], float),
        p0.kind,
        length=col([pb.length for pb in pbs]),
        amp=col([pb.amp for pb in pbs]),
        table=p0.table,
        C=C,
        r_sing=col([pb.r_sing for pb in pbs]),
    )
    return st


class LensBoundSet:
    """All profile bounds of one lens map, grouped for vectorised evaluation."""

    def __init__(self, lb: dict, field_half: float):
        self.ratio = float(lb["ratio"])
        self.flags = dict(lb["flags"])
        self.bounds = lb["bounds"]
        self.profiles = lb.get("profiles", [None] * len(self.bounds))
        groups: dict = {}
        self.shear = []
        for pb in self.bounds:
            if pb.kind == "shear":
                self.shear.append(pb)
                continue
            key = (
                (pb.kind, pb.family, id(pb.table))
                if pb.kind in ("table", "sis")
                else ("sie", id(pb))
            )
            groups.setdefault(key, []).append(pb)
        self.groups = [
            _stack(v) if len(v) > 1 or v[0].kind in ("table", "sis") else v[0]
            for v in groups.values()
        ]
        for g in self.groups:
            g.centre = np.asarray(g.centre, float).reshape(-1, 2)
        self.n_profiles = len(self.bounds)
        amax = 0.0
        for g in self.groups:
            amax += float(np.sum(g.A_max))
        for pb in self.shear:  # |alpha_shear| <= |gamma| |theta - c|
            amax += math.hypot(float(getattr(pb, "C", {}).get("g1", 0.1)), 0.1) * 2 * field_half
        # fp64 error of theta - r_j sum_p alpha_p (summation of P terms of size <= A_max, plus |theta|)
        self.delta_fp = 4 * EPS * (self.n_profiles + 4) * (field_half * 2 + self.ratio * amax + 1.0)
        self.sum_A_max = amax

    def _chunks(self, g, n):
        k = len(g.centre)
        step = max(1, int(3_000_000 // max(n, 1)))
        for i in range(0, k, step):
            yield slice(i, min(k, i + step))

    @staticmethod
    def _sub(g, sl):
        if g.kind not in (
            "table",
            "sis",
        ):  # "sie" (as before) and, 2026-11-30, the elliptical-dPIE "pie" pieces
            return g
        C = {k: (v[sl] if isinstance(v, np.ndarray) and v.ndim == 2 else v) for k, v in g.C.items()}
        return B.ProfileBound(
            g.cls,
            g.family,
            g.status,
            g.centre[sl],
            g.kind,
            length=g.length[sl] if isinstance(g.length, np.ndarray) else g.length,
            amp=g.amp[sl] if isinstance(g.amp, np.ndarray) else g.amp,
            table=g.table,
            C=C,
            r_sing=g.r_sing[sl] if isinstance(g.r_sing, np.ndarray) else g.r_sing,
        )

    def eps_triangles(self, V, mode="full", parts=False):
        """eps_T for triangles V (N,3,2) (equilateral). Returns (N,) and optionally (eps_bound, eps_noise)."""
        V = np.asarray(V, float)
        n = len(V)
        g = V.mean(axis=1)
        s = float(np.linalg.norm(V[0, 0] - V[0, 1])) if n else 0.0
        R = s / SQRT3
        tot = np.zeros(n)
        noise = np.zeros(n)
        for grp in self.groups:
            for sl in self._chunks(grp, n):
                sub = self._sub(grp, sl)
                c = sub.centre  # (k,2)
                dist = np.hypot(
                    g[None, :, 0] - c[:, 0, None], g[None, :, 1] - c[:, 1, None]
                )  # (k,N)
                d = np.maximum(dist - R, 0.0)
                D = dist + R
                tot += np.sum(sub.eps(d, D, R, s, mode=mode), axis=0)
                rv = np.abs(dist - R)
                close = rv < 1e-6
                if np.any(close):
                    ki, ni = np.nonzero(close)
                    vd = np.hypot(V[ni, :, 0] - c[ki, 0, None], V[ni, :, 1] - c[ki, 1, None]).min(
                        axis=1
                    )
                    rv = rv.copy()
                    rv[ki, ni] = vd
                noise += np.sum(sub.noise(rv, repaired=True), axis=0)
        eps = self.ratio * (tot + noise) + self.delta_fp
        if parts:
            return eps, self.ratio * tot, self.ratio * noise
        return eps

    def point_sums(self, x, shrink=0.0):
        """For points x (N,2): r_j sum_p M_up_p(|x - c_p| - shrink) and r_j sum_p noise_p(|x - c_p| - shrink) + delta_fp."""
        x = np.asarray(x, float).reshape(-1, 2)
        M = np.zeros(len(x))
        nz = np.zeros(len(x))
        for grp in self.groups:
            for sl in self._chunks(grp, len(x)):
                sub = self._sub(grp, sl)
                c = sub.centre
                dist = np.hypot(x[None, :, 0] - c[:, 0, None], x[None, :, 1] - c[:, 1, None])
                dd = np.maximum(dist - shrink, 0.0)
                M += np.sum(sub.M_env(dd), axis=0)
                nz += np.sum(sub.noise(dd), axis=0)
        return self.ratio * M, self.ratio * nz + self.delta_fp

    def input_noise(self, x, shrink=0.0):
        """Phase 6 (2026-11-30): r_j sum_p L_up_p(|x - c_p| - shrink) 8 eps (|x| + |c_p| + shrink) for points x (N,2): the
        error of evaluating alpha_p at the rounded offset x - c_p (a displacement <= 8 eps (|x| + |c_p|)) for every point
        within `shrink` of x. Families of bounds.py only; the "pie" pieces include it in their own noise already."""
        x = np.asarray(x, float).reshape(-1, 2)
        xa = np.hypot(x[:, 0], x[:, 1])
        tot = np.zeros(len(x))
        for grp in self.groups:
            if grp.kind not in ("sis", "sie", "table"):
                continue
            for sl in self._chunks(grp, len(x)):
                sub = self._sub(grp, sl)
                c = sub.centre
                dist = np.hypot(x[None, :, 0] - c[:, 0, None], x[None, :, 1] - c[:, 1, None])
                dd = np.maximum(dist - shrink, 0.0)
                with np.errstate(over="ignore", invalid="ignore"):
                    L = np.asarray(sub.L_env(dd), float)
                    w = 8 * EPS * (xa[None] + np.hypot(c[:, 0], c[:, 1])[:, None] + shrink)
                    tot += np.sum(np.where(np.isfinite(L), L * w, np.inf), axis=0)
        return self.ratio * tot


# ----------------------------------------------------------------------------- helpers
_COVERED: set = set()


def _initial(field_, cfg: CertConfig):
    scfg = sp.SolverConfig(scale=cfg.scale, precision=cfg.precision)
    if cfg.offset == (0.0, 0.0):
        if cfg.field_box:
            import solver_certified_jax as SJ

            big = SJ.padded_field(field_, cfg.scale)
            lib = sp.library_solver(big, scfg)
            tris = sp.initial_triangles(lib, big, scfg)
            key = (
                tuple(float(v) for v in field_["origin"]),
                float(field_["size"]),
                float(cfg.scale),
            )
            if key not in _COVERED:
                SJ.assert_covers(np.asarray(tris.triangles), field_)
                _COVERED.add(key)
            return lib, tris
        lib = sp.library_solver(field_, scfg)
        tris = sp.initial_triangles(lib, field_, scfg)
        return lib, tris
    big = {"origin": field_["origin"], "size": float(field_["size"]) + 2 * cfg.scale}
    lib = sp.library_solver(big, scfg)
    t0 = lib._initial_triangles(np)
    dy, dx = cfg.offset
    tris = CoordinateArrayTrianglesNp(
        coordinates=t0.coordinates,
        side_length=t0.side_length,
        x_offset=t0.x_offset + dy * cfg.scale,
        y_offset=t0.y_offset + dx * cfg.scale,
        flipped=t0.flipped,
    )
    return lib, tris


def _children(V):
    a, b, c = V[:, 0], V[:, 1], V[:, 2]
    ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
    return np.concatenate(
        [np.stack(s, 1) for s in ([a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca])]
    )


def repair_trace(lm, lbs, X, TX):
    """Re-trace points whose library trace is unreliable: non-finite (a vertex on a profile centre,
    where the library's dPIE gives 0/0) or within the range where a dPIE / NFW library deflection's
    noise exceeds bounds.NOISE_CAP (cancellation next to a centre; NFW's zero guard for r < 1e-6 rs).
    Those profiles are evaluated with the stable closed form (ProfileBound.alpha_model), which makes
    eps_triangles' capped noise valid. Zero-core centres hit exactly stay NaN (the cell is kept and
    the classifier's cut test handles it). Counted as one evaluation per repaired point."""
    if lbs is None:
        return TX, 0
    bad = ~np.all(np.isfinite(TX), axis=1)
    noisy = []
    for pb in lbs.bounds:
        if pb.kind != "table":
            continue
        c = np.asarray(pb.centre, float).reshape(2)
        r = np.hypot(X[:, 0] - c[0], X[:, 1] - c[1])
        cand = r < 0.05 * float(pb.length)
        if cand.any():
            nz = np.zeros(len(X), dtype=bool)
            nz[cand] = pb.noise(r[cand]) > B.NOISE_CAP
            if nz.any():
                noisy.append((pb, nz))
                bad |= nz
    idx = np.nonzero(bad)[0]
    if not idx.size:
        return TX, 0
    import autolens as al

    TX = TX.copy()
    pts = X[idx]
    tot = np.zeros_like(pts)
    model_mask = {id(pb): nz[idx] for pb, nz in noisy}
    for pb, prof in zip(lbs.bounds, lbs.profiles):
        with np.errstate(all="ignore"):
            a = np.asarray(prof.deflections_yx_2d_from(grid=al.Grid2DIrregular(pts)), float)
        if pb.kind == "table":
            c = np.asarray(pb.centre, float).reshape(2)
            use = model_mask.get(id(pb), np.zeros(len(pts), dtype=bool)) | (
                np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1]) < 1e-12
            )
            if use.any():
                a[use] = pb.alpha_model(pts[use])
        tot += a
    lm._count(len(idx))
    TX[idx] = pts - lbs.ratio * tot
    return TX, int(len(idx))


def _trace_unique(lm, V, lbs=None):
    flat = V.reshape(-1, 2)
    uniq, inv = np.unique(flat, axis=0, return_inverse=True)
    T = lm.beta(uniq)
    T, _ = repair_trace(lm, lbs, uniq, T)
    return T[inv.reshape(-1)].reshape(V.shape)


def _keep(T, beta_s, eps):
    dist = sp.tri_distance(T, beta_s)
    finite = np.all(np.isfinite(T.reshape(len(T), -1)), axis=1)
    return (~finite) | (dist <= eps), dist


def _dist_points_to_triangle(P, tri):
    """Distance from each point P (m,2) to one filled triangle tri (3,2)."""
    return _pt_tri(P, tri)


def _pt_tri(P, tri):
    a, b, c = tri

    def seg(u, v):
        uv = v - u
        t = np.clip(((P - u) @ uv) / max(float(uv @ uv), 1e-300), 0, 1)
        return np.hypot(*(P - (u + t[:, None] * uv)).T)

    d = np.minimum(np.minimum(seg(a, b), seg(b, c)), seg(c, a))
    cr = lambda u, v, w: (v[0] - u[0]) * (w[:, 1] - u[1]) - (v[1] - u[1]) * (w[:, 0] - u[0])
    s1, s2, s3 = cr(a, b, P), cr(b, c, P), cr(c, a, P)
    inside = ((s1 >= 0) & (s2 >= 0) & (s3 >= 0)) | ((s1 <= 0) & (s2 <= 0) & (s3 <= 0))
    return np.where(inside, 0.0, d)


def _jac_det(J):
    return J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]


def newton_lean(lm, x0, beta_s, tol=1e-10, max_iter=40, max_step=0.05):
    """Damped Newton with the FD Jacobian: full step first, halve only on failure (1 evaluation per try)."""
    x = np.asarray(x0, float).reshape(-1, 2).copy()
    if not len(x):
        return x, np.zeros(0)
    r = lm.beta(x) - beta_s
    n = np.hypot(r[:, 0], r[:, 1])
    n = np.where(np.isfinite(n), n, np.inf)
    active = np.isfinite(n) & (n >= tol)
    for _ in range(max_iter):
        idx = np.nonzero(active)[0]
        if not idx.size:
            break
        J = lm.jacobian(x[idx])
        det = _jac_det(J)
        ok = np.isfinite(det) & (np.abs(det) > 1e-300)
        active[idx[~ok]] = False
        idx, J, det = idx[ok], J[ok], det[ok]
        if not idx.size:
            break
        ri = r[idx]
        dx = -np.stack(
            [
                (J[:, 1, 1] * ri[:, 0] - J[:, 0, 1] * ri[:, 1]) / det,
                (-J[:, 1, 0] * ri[:, 0] + J[:, 0, 0] * ri[:, 1]) / det,
            ],
            axis=1,
        )
        L = np.hypot(dx[:, 0], dx[:, 1])
        dx *= np.minimum(1.0, max_step / np.maximum(L, 1e-300))[:, None]
        todo = np.arange(len(idx))
        lam = 1.0
        for _h in range(14):
            if not todo.size:
                break
            trial = x[idx[todo]] + lam * dx[todo]
            tr = lm.beta(trial) - beta_s
            tn = np.hypot(tr[:, 0], tr[:, 1])
            better = np.isfinite(tn) & (tn < n[idx[todo]])
            acc = idx[todo[better]]
            x[acc] = trial[better]
            r[acc] = tr[better]
            n[acc] = tn[better]
            todo = todo[~better]
            lam *= 0.5
        active[idx[todo]] = False  # no decrease: stalled
        active &= n >= tol
    return x, n


class Classifier:
    def __init__(self, lm, beta_s, lbs: LensBoundSet, cfg: CertConfig):
        self.lm, self.beta_s, self.lbs, self.cfg = lm, np.asarray(beta_s, float), lbs, cfg
        self.balls = []  # dict(x, rho, mu, residual, kappa, normA)
        self.stats = {
            "ball_tests": 0,
            "ball_ok": 0,
            "newton_starts": 0,
            "subdiv_children": 0,
            "subdiv_excluded": 0,
            "cut_excluded": 0,
            "single_profile_evals": 0,
            "ball_fail_reasons": {},
        }
        # zero-core (singular) profiles for the cut test
        self.singular = []
        for pb, prof in zip(lbs.bounds, lbs.profiles):
            if pb.kind in ("sis", "sie") or (
                pb.kind == "table" and pb.family == "dpie" and pb.C["ra"] == 0.0
            ):
                self.singular.append((pb, prof))
        self.sing_centres = np.array(
            [np.asarray(pb.centre, float).reshape(2) for pb, _ in self.singular], float
        ).reshape(-1, 2)
        self._cut_curves = {}

    def cut_curve(self, j):
        """alpha_p on a circle round the centre of singular profile j (degree-0 homogeneous: SIS / SIE),
        at 7200 angles, and the sampling error bound C_L * dphi / 2."""
        if j not in self._cut_curves:
            import autolens as al

            pb, prof = self.singular[j]
            c = np.asarray(pb.centre, float).reshape(2)
            phis = np.linspace(0, 2 * np.pi, 7200, endpoint=False)
            r0 = float(pb.C["b"] if pb.kind == "sis" else pb.C["C_A"])
            pts = c + r0 * np.stack([np.sin(phis), np.cos(phis)], 1)
            a = np.asarray(prof.deflections_yx_2d_from(grid=al.Grid2DIrregular(pts)), float)
            self.stats["single_profile_evals"] += len(pts)
            CL = float(pb.C["b"] if pb.kind == "sis" else pb.C["C_L"])
            self._cut_curves[j] = (
                a,
                CL * (2 * np.pi / 7200) / 2 + float(pb.noise(np.array([r0]))[0]),
            )
        return self._cut_curves[j]

    # --- certification -------------------------------------------------------------------
    def ball_test(self, x0, r0, rho):
        """Krawczyk / Kantorovich ball test around a polished point. Returns (ok, info, J0)."""
        self.stats["ball_tests"] += 1
        h = min(
            FD_H, max(0.1 * rho, 1e-8)
        )  # FD step: its error M h/2 must stay below the ball's K rho
        J0 = self.lm.jacobian(x0[None], step=h)[0]
        det = J0[0, 0] * J0[1, 1] - J0[0, 1] * J0[1, 0]
        info = {"rho": float(rho), "det": float(det), "fd_step": h}
        if not np.isfinite(det) or det == 0:
            info["reason"] = "singular J0"
            return False, info, J0
        A = np.linalg.inv(J0)
        nA = float(np.linalg.norm(A, 2))
        Mh, nh = self.lbs.point_sums(x0, shrink=h)
        KB, _ = self.lbs.point_sums(x0, shrink=rho)
        _, nres = self.lbs.point_sums(x0, shrink=0.0)
        if getattr(
            self.cfg, "input_noise", False
        ):  # phase 6: input-rounding term (existing families)
            nh = nh + self.lbs.input_noise(x0, shrink=h)
            nres = nres + self.lbs.input_noise(x0, shrink=0.0)
        eJ = math.sqrt(2.0) * (Mh[0] * h / 2 + nh[0] / h)
        kappa = nA * (KB[0] * rho + eJ)
        lhs = nA * (r0 + nres[0]) + kappa * rho
        info.update(kappa=float(kappa), normA=nA, K_B=float(KB[0]), e_J=float(eJ), lhs=float(lhs))
        ok = bool(np.isfinite(kappa) and kappa < 1 and lhs <= rho)
        if not ok:
            info["reason"] = "kappa>=1" if not (np.isfinite(kappa) and kappa < 1) else "no self-map"
            self.stats["ball_fail_reasons"][info["reason"]] = (
                self.stats["ball_fail_reasons"].get(info["reason"], 0) + 1
            )
        return ok, info, J0

    def _add_ball(self, x0, r0, rho, info, J0):
        det = J0[0, 0] * J0[1, 1] - J0[0, 1] * J0[1, 0]
        self.balls.append(
            {
                "x": x0.copy(),
                "rho": float(rho),
                "residual": float(r0),
                "mu": float(1.0 / det),
                "kappa": info["kappa"],
                "normA": info["normA"],
                "parity": int(np.sign(det)),
            }
        )
        self.stats["ball_ok"] += 1

    def covered(self, V):
        """(n,) bool: cell inside some certified ball."""
        out = np.zeros(len(V), dtype=bool)
        for b in self.balls:
            dmax = np.hypot(V[..., 0] - b["x"][0], V[..., 1] - b["x"][1]).max(axis=1)
            out |= dmax <= b["rho"]
        return out

    def _try_root(self, x, r, mem, V):
        if not (np.isfinite(r) and r < 1e-6):
            return False
        if self.covered(V[mem]).all():
            return True
        rho = max(float(np.hypot(V[mem, :, 0] - x[0], V[mem, :, 1] - x[1]).max()), 1e-9)
        ok, info, J0 = self.ball_test(x, r, rho)
        if ok:
            self._add_ball(x, r, rho, info, J0)
        return ok

    def try_cells(self, V, T, last):
        """Try to certify cells V (n,3,2) with traced vertices T. Returns covered mask."""
        cov = self.covered(V)
        if cov.all():
            return cov
        idx = np.nonzero(~cov)[0]
        s = float(np.linalg.norm(V[0, 0] - V[0, 1]))
        cent = V[idx].mean(axis=1)
        if len(idx) > 1:
            pairs = cKDTree(cent).query_pairs(1.2 * s, output_type="ndarray")
            m = coo_matrix(
                (np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(idx), len(idx))
            )
            ncomp, lab = connected_components(m, directed=False)
        else:
            ncomp, lab = 1, np.zeros(1, dtype=int)
        res_v = np.hypot(*(T[idx] - self.beta_s).transpose(2, 0, 1))  # (m,3)
        res_v = np.where(np.isfinite(res_v), res_v, np.inf)
        seeds, members = [], []
        for k in range(ncomp):
            loc = np.nonzero(lab == k)[0]
            i, j = np.unravel_index(np.argmin(res_v[loc]), res_v[loc].shape)
            if np.isfinite(res_v[loc][i, j]):
                seeds.append(V[idx[loc[i]], j])
                members.append(idx[loc])
        retry = []
        if seeds:
            self.stats["newton_starts"] += len(seeds)
            x, r = newton_lean(self.lm, np.asarray(seeds), self.beta_s, max_step=max(20 * s, 1e-3))
            for k, mem in enumerate(members):
                if self._try_root(x[k], r[k], mem, V):
                    cov[mem] = True
                elif (np.isfinite(r[k]) and r[k] < 1e-6 and len(mem) > 1) or last:
                    retry.extend(mem.tolist())  # maybe several roots: per-cell Newton
        retry = np.array(sorted(set(retry)), dtype=int)
        if len(retry):
            retry = retry[~self.covered(V[retry])]
        if len(retry):
            self.stats["newton_starts"] += len(retry)
            x, r = newton_lean(
                self.lm, V[retry].mean(axis=1), self.beta_s, max_step=max(20 * s, 1e-3)
            )
            good = np.isfinite(r) & (r < 1e-6)
            roots, assign = [], -np.ones(len(retry), dtype=int)
            for i in np.argsort(np.where(good, r, np.inf)):
                if not good[i]:
                    break
                for q, (xr, _) in enumerate(roots):
                    if np.hypot(*(x[i] - xr)) <= DEDUP:
                        assign[i] = q
                        break
                else:
                    roots.append((x[i], r[i]))
                    assign[i] = len(roots) - 1
            for q, (xr, rr) in enumerate(roots):
                self._try_root(xr, rr, retry[assign == q], V)
        cov |= self.covered(V)
        return cov

    # --- exclusion near zero-core centres (cut test) ---------------------------------------
    def cut_exclude(self, V, T):
        """(n,) bool: cell proven empty by the cut test of a zero-core profile whose centre it may contain.

        f_rest = beta + r_j alpha_p is interpolated with the bound of the other profiles; a root needs
        |beta_s - f_rest(x)| = r_j |alpha_p(x)| in r_j [A_lo, A_hi] (SIS b; SIE angular min/max;
        zero-core dPIE [a(D), b0]). Excluded if that interval misses [dmin - eps_rest, dmax + eps_rest]."""
        n = len(V)
        out = np.zeros(n, dtype=bool)
        if not len(self.singular) or not n:
            return out
        g = V.mean(axis=1)
        s = float(np.linalg.norm(V[0, 0] - V[0, 1]))
        R = s / SQRT3
        dist = np.hypot(
            g[:, None, 0] - self.sing_centres[None, :, 0],
            g[:, None, 1] - self.sing_centres[None, :, 1],
        )
        near = dist <= R * (1 + 1e-9) + 4 * s  # cells containing or next to a zero-core centre
        if not near.any():
            return out
        eps_T = self.lbs.eps_triangles(V, mode="full")
        rj = self.lbs.ratio
        for ci, pj in zip(*np.nonzero(near)):
            if out[ci]:
                continue
            pb, prof = self.singular[pj]
            import autolens as al

            with np.errstate(all="ignore"):
                ap = np.asarray(prof.deflections_yx_2d_from(grid=al.Grid2DIrregular(V[ci])), float)
            self.stats["single_profile_evals"] += 3
            frest = T[ci] + rj * ap
            cpb = np.asarray(pb.centre, float).reshape(2)
            rvs = np.hypot(V[ci][:, 0] - cpb[0], V[ci][:, 1] - cpb[1])
            # vertices on / within round-off of the centre: the implemented alpha_p is unreliable there
            bad = (
                ~np.all(np.isfinite(frest), axis=1)
                | (rvs < np.maximum(float(np.max(pb.r_sing)), 1e-9))
                | (pb.noise(rvs) > B.NOISE_CAP)
            )
            if bad.any():
                # a vertex on (or at round-off from) the singular centre: f_rest from the other profiles directly
                vb = V[ci][bad]
                tot = np.zeros_like(vb)
                for q, prq in enumerate(self.lbs.profiles):
                    if prq is prof:
                        continue
                    tot += np.asarray(
                        prq.deflections_yx_2d_from(grid=al.Grid2DIrregular(vb)), float
                    )
                self.lm._count(len(vb))  # one full-lens-equivalent evaluation per such vertex
                self.stats["rest_evals"] = self.stats.get("rest_evals", 0) + len(vb)
                frest[bad] = vb - rj * tot
                if not np.all(np.isfinite(frest)):
                    continue
            dc = dist[ci, pj]
            d, D = max(dc - R, 0.0), dc + R
            eps_p = float(pb.eps(np.array([d]), np.array([D]), R, s, mode="full")[0])
            nz_all = float(
                pb.noise(np.array([rvs.min()]), repaired=True)[0]
            )  # what eps_T charged for p
            nz_p = (
                float(pb.noise(rvs[~bad]).max()) if (~bad).any() else 0.0
            )  # alpha_p used at these vertices
            eps_rest = eps_T[ci] - rj * (eps_p + nz_all) + rj * nz_p
            if not np.isfinite(eps_rest):
                continue
            if pb.kind in ("sis", "sie"):
                # directional test: a root needs beta_s + r_j alpha_p(phi) within eps_rest of f_rest_lin(T)
                curve, err = self.cut_curve(pj)
                q = self.beta_s[None] + rj * curve
                dm = float(_dist_points_to_triangle(q, frest).min())
                if dm > eps_rest + rj * err:
                    out[ci] = True
                continue
            else:
                lo = float(B.dpie_parts(np.array([D]), 0.0, pb.C["rs"], pb.C["b0"])[0][0]) / (
                    1 + 1e-9
                )
                hi = (
                    float(B.dpie_parts(np.array([d]), 0.0, pb.C["rs"], pb.C["b0"])[0][0])
                    if d > 0
                    else pb.C["b0"]
                ) * (1 + 1e-9)
            lo = lo - nz_p  # implemented-vs-exact noise of alpha_p itself
            hi = hi + nz_p
            dmin = float(sp.tri_distance(frest[None], self.beta_s)[0])
            dmax = float(np.hypot(*(frest - self.beta_s).T).max())
            if dmin - eps_rest > rj * hi or dmax + eps_rest < rj * lo:
                out[ci] = True
        self.stats["cut_excluded"] += int(out.sum())
        return out

    def run(self, V, T):
        """Classify final cells. Returns per-cell status array and unresolved records."""
        n = len(V)
        status = np.array(["pending"] * n, dtype=object)
        orig = np.arange(n)
        PV, PT = V, T
        any_cov = np.zeros(n, dtype=bool)
        unresolved = []
        for depth in range(self.cfg.extra_levels + 1):
            if not len(PV):
                break
            last = depth == self.cfg.extra_levels
            cut = self.cut_exclude(PV, PT)
            PV, PT, orig = PV[~cut], PT[~cut], orig[~cut]
            if not len(PV):
                break
            cov = self.try_cells(PV, PT, last)
            any_cov[np.unique(orig[cov])] = True
            left = ~cov
            PV, PT, orig = PV[left], PT[left], orig[left]
            if not len(PV) or last:
                break
            CV = _children(PV)
            corig = np.tile(orig, 4)
            self.stats["subdiv_children"] += len(CV)
            CT = _trace_unique(self.lm, CV, self.lbs)
            eps = self.lbs.eps_triangles(CV, mode="full")
            keep, _ = _keep(CT, self.beta_s, eps)
            self.stats["subdiv_excluded"] += int((~keep).sum())
            PV, PT, orig = CV[keep], CT[keep], corig[keep]
        left_set = set(np.unique(orig).tolist()) if len(PV) else set()
        for i in range(n):
            if i in left_set:
                status[i] = "unresolved"
            elif any_cov[i]:
                status[i] = "certified-unique"
            else:
                status[i] = "certified-empty"
        for i in sorted(left_set):
            J = self.lm.jacobian(V[i])
            det = _jac_det(J)
            sub = PV[orig == i]
            dsing = (
                float(np.hypot(*(self.sing_centres - V[i].mean(axis=0)).T).min())
                if len(self.sing_centres)
                else None
            )
            unresolved.append(
                {
                    "cell": V[i].tolist(),
                    "centroid": V[i].mean(axis=0).tolist(),
                    "det_signs": [int(np.sign(v)) if np.isfinite(v) else 0 for v in det],
                    "n_leftover_descendants": int(len(sub)),
                    "leftover_side": float(np.linalg.norm(sub[0, 0] - sub[0, 1]))
                    if len(sub)
                    else None,
                    "dist_nearest_zero_core_centre": dsing,
                }
            )
        return status, unresolved


# ----------------------------------------------------------------------------- solve
def solve_certified(lm, beta_s, field_, cfg: CertConfig, targets=None, lb=None) -> dict:
    t0 = time.perf_counter()
    beta_s = np.asarray(beta_s, float)
    lm.reset_counters()
    lb = lb or B.lens_bounds(lm)
    half = (
        float(field_["size"]) / 2
        + abs(float(field_["origin"][0]))
        + abs(float(field_["origin"][1]))
        + 2 * cfg.scale
    )
    lbs = LensBoundSet(lb, half)
    flags = dict(lbs.flags)
    flags["aborted"] = None
    out = {
        "config": cfg.label(),
        "images": np.zeros((0, 2)),
        "roots": [],
        "unresolved": [],
        "levels": [],
        "flags": flags,
        "families": lb["families"],
        "ratio": lbs.ratio,
        "missing": lb["missing"],
    }
    if flags["multi_plane"] or flags["no_bound"] or flags["ratio_inconsistent"]:
        out["refused"] = True
        out["counts"] = dict(lm.counts)
        out["wall_s"] = time.perf_counter() - t0
        return out
    lib, tris = _initial(field_, cfg)
    n_levels = int(math.ceil(math.log2(cfg.scale / cfg.precision))) + 1
    targets = None if targets is None else np.asarray(targets, float).reshape(-1, 2)
    final_V = final_T = None
    for level in range(n_levels):
        bucket = "step0" if level == 0 else "later"
        before = lm.counts[bucket]
        side = float(tris.side_length)
        if len(tris) > cfg.max_search:
            flags["aborted"] = (
                f"search set {len(tris)} > max_search {cfg.max_search} at level {level}"
            )
            break
        if len(tris) == 0:
            out["levels"].append(dict(level=level, side=side, searched=0, kept=0, evals=0))
            final_V = np.zeros((0, 3, 2))
            final_T = np.zeros((0, 3, 2))
            break
        with lm.phase(bucket):
            plane = lib._plane_triangles(
                tracer=lm.tracer, triangles=tris, xp=np, plane_redshift=lm.source_redshift
            )
        pv = np.asarray(plane.vertices)
        with lm.phase(bucket):
            pv, nrep = repair_trace(lm, lbs, np.asarray(tris.vertices), pv)
        T = pv[np.asarray(plane.indices)]
        V = np.asarray(tris.triangles)
        eps = lbs.eps_triangles(V, mode=cfg.mode)
        keep, dist = _keep(T, beta_s, eps)
        idx = np.nonzero(keep)[0]
        rec = dict(
            level=level,
            side=side,
            searched=int(len(tris)),
            kept=int(idx.size),
            repaired=nrep,
            evals=int(lm.counts[bucket] - before),
            eps_median_kept=float(np.median(eps[idx])) if idx.size else None,
        )
        if targets is not None and len(targets):
            rec["target_in_search"] = sp.targets_in(V, targets, side).tolist()
            rec["target_in_kept"] = sp.targets_in(V[idx], targets, side).tolist()
        out["levels"].append(rec)
        kept = tris.for_indexes(indexes=idx)
        if level == n_levels - 1:
            final_V, final_T = V[idx], T[idx]
        else:
            tris = kept.up_sample()
    kept_per_level = [r["kept"] for r in out["levels"]]
    peak = max(kept_per_level, default=0)
    flags["overflow_at_cap"] = {str(c): bool(peak > c) for c in CAPS}
    out["kept_per_level"] = kept_per_level
    out["searched_per_level"] = [r["searched"] for r in out["levels"]]
    out["evals_per_level"] = [r["evals"] for r in out["levels"]]
    out["peak_kept"] = peak
    out["counts_search"] = dict(lm.counts)
    if flags["aborted"] or final_V is None:
        out["counts"] = dict(lm.counts)
        out["wall_s"] = time.perf_counter() - t0
        return out
    out["n_final_cells"] = int(len(final_V))
    if not cfg.classify:
        out["counts"] = dict(lm.counts)
        out["wall_s"] = time.perf_counter() - t0
        out["final_cells"] = final_V
        return out
    with lm.phase("finish"):
        clf = Classifier(lm, beta_s, lbs, cfg)
        status, unresolved = (
            clf.run(final_V, final_T) if len(final_V) else (np.zeros(0, dtype=object), [])
        )
    # certified roots, de-duplicated
    # de-duplicate at 1e-6"; a ball centre inside another certified ball is that ball's unique root
    roots = []
    for b in sorted(clf.balls, key=lambda b: b["residual"]):
        dd = [np.hypot(*(b["x"] - r["x"])) for r in roots]
        if any(d <= DEDUP or d <= min(b["rho"], r["rho"]) for d, r in zip(dd, roots)):
            continue
        roots.append(b)
    out["roots"] = [
        {
            "position": r["x"].tolist(),
            "mu": r["mu"],
            "residual": r["residual"],
            "rho": r["rho"],
            "kappa": r["kappa"],
            "parity": r["parity"],
        }
        for r in roots
    ]
    imgs = np.array([r["x"] for r in roots if abs(r["mu"]) > cfg.mu_threshold]).reshape(-1, 2)
    if cfg.field_box:  # phase 5: the contract is the field box
        o, h = np.asarray(field_["origin"], float), 0.5 * float(field_["size"])
        imgs = imgs[np.abs(imgs - o).max(axis=1) <= h] if len(imgs) else imgs
    out["images"] = imgs
    out["parity_sum_all_certified"] = int(sum(r["parity"] for r in roots))
    out["unresolved"] = unresolved
    out["cell_status"] = {
        k: int(np.sum(status == k)) for k in ("certified-unique", "certified-empty", "unresolved")
    }
    out["classifier"] = clf.stats
    out["final_cells"] = final_V
    out["final_status"] = status
    out["counts"] = dict(lm.counts)
    out["evals_finish"] = int(lm.counts["finish"])
    out["wall_s"] = time.perf_counter() - t0
    return out
