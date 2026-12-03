# RESEARCH PROTOTYPE (point_solver_robust, 2026-11-28 to 2026-12-03), not library code: kept because it is the
# code the evidence in results/cluster/image_plane/point_solver/ was produced with. The library version is
# al.CertifiedPointSolver (PyAutoLens#909). See scripts/cluster/image_plane/point_solver/README.md.
"""Seed, polish, account: the Fast / Adaptive solver family (NumPy fp64 prototype).

    cfg = SeedConfig(h=0.2, rule="ii", rings=True, ...)
    out = solve(problem.lensmap, problem.beta, problem.field, cfg)   # {"images", "stats", "flags", ...}

1. Seeds (shared by every source of one lens model; cached in SEED_CACHE by tracer identity)
   a. lattice: spacing h over the field (inclusive of the edges), shifted by offset*h;
   b. rings around every mass-profile centre (external shear excluded, duplicates merged):
      n_r rings, geometric radii from ring_fmin*s to max(ring_fmax*s, ring_rmax_h*h), n_theta
      points each (alternate rings rotated by half a step). Per-profile scale s: einstein_radius
      if present; else dPIE b0 capped at rs (b0 ~ Einstein radius when b0 << rs); else a core
      radius (core_radius / ra / r_core) if > 0; else FALLBACK = h (the lattice spacing).
      Profiles with s > ring_max_scale_h*h (e.g. the BCG / NFW halo) are left to the lattice;
   c. critical seeds (optional): midpoints of lattice edges across which det A changes sign.
   The table stores alpha = theta - beta and A = d beta / d theta at every seed for one source
   plane. For another source plane of the same tracer (single lens plane only), alpha and I - A
   rescale exactly by the distance ratio (checked at a probe point).

2. Per-source candidate selection from the table
   (i)   strict triangle containment on the lattice (each cell split along its diagonal); the
         seed is the affine root inside the triangle (barycentric), rank score 0.
   (ii)  linearised root: keep seeds with |A^-1 (beta_s - beta(seed))| <= c * local spacing;
         rank score |d| / spacing.
   (iii) local minima of |beta - beta_s| over the 8 lattice neighbours, plus centres of cells
         whose four corners bracket zero in both components (the oracle / lenstronomy rule);
         rank score |r| / h.
   Ring and critical seeds always use (ii) with their own local spacing. Candidates from all
   sets are ranked together by score and capped at K; the number dropped is "overflow".

3. Polish: fixed-iteration damped Newton, batched. Each iteration takes the Newton step capped
   at cap (initially cap_factor * seed spacing); a step that does not reduce |r| is undone and
   that point's cap halved (successful steps double it, up to the initial value). One (beta, A)
   evaluation per point per iteration, at the trial point, so after n_iter steps the residual
   and Jacobian at the final point are known with no extra evaluation. Seeds that are table
   points start from the table's (beta, A) at no cost; other seeds pay one evaluation first.
   Accept: |r| < 1e-8" and |A^-1 r| < 1e-7". De-duplicate at 1e-6". Parity sum of accepted
   roots (sign det A) is recorded, then the |mu| > mu_thr cut.

Cost accounting (stats, per source): JAX-equivalent evaluations count a value as 1 and a value
plus Jacobian as 3 (forward mode); NumPy here uses central differences (5 per point).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, asdict, field as dfield

import numpy as np

FD = 1e-5
ACC_RES = 1e-8
ACC_STEP = 1e-7
DEDUP = 1e-6
SEED_CACHE: dict = {}


@dataclass
class SeedConfig:
    h: float = 0.2
    offset: tuple = (0.0, 0.0)  # lattice shift in units of h
    rule: str = "ii"  # lattice selection rule: "i", "ii", "iii"
    c: float = 1.0  # rule (ii) threshold in units of the seed's local spacing
    lattice_jac: str = (
        "exact"  # "exact" (3 evals/pt in JAX) or "lattice" (differences of lattice nodes, free)
    )
    rings: bool = False
    ring_n_r: int = 5
    ring_n_theta: int = 12
    ring_fmin: float = 0.1
    ring_fmax: float = 2.0
    ring_rmax_h: float = 1.0  # outermost ring at least this many lattice spacings
    ring_max_scale_h: float = 10.0
    ring_bridge: bool = False  # True: n_r rings in [fmin s, fmax s] + ratio-2 rings out to rmax_h*h
    crit: bool = False
    K: int = 100
    n_iter: int = 20
    cap_factor: float = 1.0
    mu_thr: float = 0.1
    name: str = ""

    def to_dict(self):
        d = asdict(self)
        d["offset"] = list(self.offset)
        return d

    def label(self):
        s = f"h{self.h:g}_r{self.rule}"
        if self.rule == "ii":
            s += f"c{self.c:g}" + ("L" if self.lattice_jac == "lattice" else "")
        elif (self.rings or self.crit) and self.c != 1.0:
            s += f"c{self.c:g}"
        if self.rings:
            s += f"_ring{self.ring_n_r}x{self.ring_n_theta}"
            if self.ring_bridge:
                s += f"b{self.ring_fmin:g}-{self.ring_fmax:g}o{self.ring_rmax_h:g}"
        if self.crit:
            s += "_crit"
        s += f"_K{self.K}_it{self.n_iter}"
        if any(self.offset):
            s += f"_off{self.offset[0]:g},{self.offset[1]:g}"
        return s


# ----------------------------------------------------------------------------- evaluation
def eval_beta_jac(lm, pts, jac=True):
    """beta (N,2) and A (N,2,2) (columns d/dy, d/dx) in ONE batched call of 5N points."""
    p = np.asarray(pts, float).reshape(-1, 2)
    n = len(p)
    if not n:
        return np.zeros((0, 2)), np.zeros((0, 2, 2))
    if not jac:
        return lm.beta(p), None
    dy, dx = np.array([FD, 0.0]), np.array([0.0, FD])
    t = lm.beta(np.concatenate([p, p + dy, p - dy, p + dx, p - dx]))
    b = t[:n]
    cy = (t[n : 2 * n] - t[2 * n : 3 * n]) / (2 * FD)
    cx = (t[3 * n : 4 * n] - t[4 * n :]) / (2 * FD)
    return b, np.stack([cy, cx], axis=-1)


def _solve2(A, r):
    """A^-1 r for (N,2,2), (N,2); returns (N,2) and det."""
    det = A[:, 0, 0] * A[:, 1, 1] - A[:, 0, 1] * A[:, 1, 0]
    with np.errstate(all="ignore"):
        x = np.stack(
            [
                (A[:, 1, 1] * r[:, 0] - A[:, 0, 1] * r[:, 1]) / det,
                (-A[:, 1, 0] * r[:, 0] + A[:, 0, 0] * r[:, 1]) / det,
            ],
            axis=1,
        )
    return x, det


# ----------------------------------------------------------------------------- seeds
def profile_scale(p, h):
    q = p["parameters"]
    if q.get("einstein_radius", 0) > 0:
        return float(q["einstein_radius"]), "einstein_radius"
    if q.get("b0", 0) > 0:
        rs = q.get("rs", np.inf) or np.inf
        return float(min(q["b0"], rs)), "b0"
    for k in ("core_radius", "ra", "r_core"):
        if q.get(k, 0) > 0:
            return float(q[k]), k
    return float(h), "fallback_h"


def ring_points(lm, cfg):
    """Ring seeds and their local spacing; one ring set per distinct (centre, scale)."""
    seen, pts, sp, info = set(), [], [], []
    ang0 = 2 * np.pi * np.arange(cfg.ring_n_theta) / cfg.ring_n_theta
    for p in lm.profiles():
        if "Shear" in p["class"]:
            continue
        s, src = profile_scale(p, cfg.h)
        if s > cfg.ring_max_scale_h * cfg.h:
            info.append({"class": p["class"], "scale": s, "source": src, "skipped": "scale >> h"})
            continue
        key = (round(p["centre"][0], 6), round(p["centre"][1], 6), round(s, 6))
        if key in seen:
            continue
        seen.add(key)
        if cfg.ring_bridge:
            # n_r rings in [fmin s, fmax s], then bridge rings at radius ratio 2 out to rmax_h * h
            radii = list(np.geomspace(cfg.ring_fmin * s, cfg.ring_fmax * s, cfg.ring_n_r))
            r_out = cfg.ring_rmax_h * cfg.h
            while radii[-1] * 2 < r_out:
                radii.append(radii[-1] * 2)
            if radii[-1] < r_out:
                radii.append(r_out)
            radii = np.asarray(radii)
        else:
            r0, r1 = cfg.ring_fmin * s, max(cfg.ring_fmax * s, cfg.ring_rmax_h * cfg.h)
            radii = np.geomspace(r0, r1, cfg.ring_n_r) if cfg.ring_n_r > 1 else np.array([r1])
        gaps = np.diff(
            radii, prepend=radii[0] * (radii[0] / radii[1]) if len(radii) > 1 else 0.5 * r0
        )
        for k, (r, g) in enumerate(zip(radii, gaps)):
            a = ang0 + (np.pi / cfg.ring_n_theta) * (k % 2)
            pts.append(
                np.stack([p["centre"][0] + r * np.sin(a), p["centre"][1] + r * np.cos(a)], 1)
            )
            sp.append(np.full(cfg.ring_n_theta, max(g, 2 * np.pi * r / cfg.ring_n_theta)))
        info.append({"class": p["class"], "scale": s, "source": src})
    if not pts:
        return np.zeros((0, 2)), np.zeros(0), info
    return np.concatenate(pts), np.concatenate(sp), info


def lattice_axes(field_, h, offset):
    oy, ox = field_["origin"]
    half = 0.5 * field_["size"]
    n = int(np.floor(field_["size"] / h + 1e-9)) + 1
    ys = oy - half + h * (np.arange(n) + offset[0])
    xs = ox - half + h * (np.arange(n) + offset[1])
    return ys, xs


class SeedTable:
    """Seeds of one lens model at one reference source plane (rescaled for other planes)."""

    def __init__(self, lm, field_, cfg):
        t0 = time.perf_counter()
        self.ref_z = lm.source_redshift
        self.h = cfg.h
        need_lat_jac = cfg.rule == "ii" or cfg.crit
        exact = need_lat_jac and cfg.lattice_jac == "exact"
        ys, xs = lattice_axes(field_, cfg.h, cfg.offset)
        self.ys, self.xs = ys, xs
        yy, xx = np.meshgrid(ys, xs, indexing="ij")
        lat = np.stack([yy.ravel(), xx.ravel()], 1)
        self.n_lat = len(lat)
        b, A = eval_beta_jac(lm, lat, jac=exact)
        if need_lat_jac and not exact:
            B = b.reshape(len(ys), len(xs), 2)
            gy = np.gradient(B, cfg.h, axis=0)
            gx = np.gradient(B, cfg.h, axis=1)
            A = np.stack([gy, gx], axis=-1).reshape(-1, 2, 2)
        self.lat_alpha = lat - b
        self.lat_A = A
        self.lat = lat
        jaxeq = self.n_lat * (3 if exact else 1)
        calls = 1
        # critical seeds
        crit = np.zeros((0, 2))
        if cfg.crit:
            det = (A[:, 0, 0] * A[:, 1, 1] - A[:, 0, 1] * A[:, 1, 0]).reshape(len(ys), len(xs))
            s = np.sign(det)
            ey = np.nonzero(s[:-1] != s[1:])
            ex = np.nonzero(s[:, :-1] != s[:, 1:])
            crit = np.concatenate(
                [
                    np.stack([ys[ey[0]] + cfg.h / 2, xs[ey[1]]], 1),
                    np.stack([ys[ex[0]], xs[ex[1]] + cfg.h / 2], 1),
                ]
            )
        rp, rsp, self.ring_info = (
            ring_points(lm, cfg) if cfg.rings else (np.zeros((0, 2)), np.zeros(0), [])
        )
        extra = np.concatenate([rp, crit])
        self.extra = extra
        self.extra_sp = np.concatenate([rsp, np.full(len(crit), cfg.h / 2)])
        self.extra_kind = np.concatenate([np.ones(len(rp), int), np.full(len(crit), 2)])
        if len(extra):
            be, Ae = eval_beta_jac(lm, extra)
            self.extra_alpha, self.extra_A = extra - be, Ae
            jaxeq += 3 * len(extra)
            calls += 1 if cfg.crit else 0  # rings can share the lattice batch; crit needs det first
        else:
            self.extra_alpha, self.extra_A = np.zeros((0, 2)), np.zeros((0, 2, 2))
        self.n_ring, self.n_crit = len(rp), len(crit)
        self.jaxeq = jaxeq
        self.calls = calls
        self.wall = time.perf_counter() - t0
        self._ratio = {self.ref_z: 1.0}
        self._lm_ref = lm

    def ratio(self, lm):
        z = lm.source_redshift
        if z not in self._ratio:
            probe = np.array([[3.1, 2.7]])
            a_ref = probe - self._lm_ref.beta(probe)
            a = probe - lm.beta(probe)
            r = a / a_ref
            if not np.allclose(r, r.flat[0], rtol=1e-9):
                raise ValueError("deflection does not rescale: more than one lens plane?")
            self._ratio[z] = float(r.flat[0])
        return self._ratio[z]

    def at(self, lm):
        """(beta, A) of lattice and extra seeds for lm's source plane."""
        r = self.ratio(lm)
        I = np.eye(2)[None]
        bl = self.lat - r * self.lat_alpha
        Al = None if self.lat_A is None else I - r * (I - self.lat_A)
        be = self.extra - r * self.extra_alpha
        Ae = I - r * (I - self.extra_A) if len(self.extra) else self.extra_A
        return bl, Al, be, Ae


def get_table(lm, field_, cfg):
    key = (
        id(lm.raw_tracer),
        cfg.h,
        tuple(cfg.offset),
        cfg.rule == "ii" or cfg.crit,
        cfg.lattice_jac,
        cfg.crit,
        cfg.rings
        and (
            cfg.ring_n_r,
            cfg.ring_n_theta,
            cfg.ring_fmin,
            cfg.ring_fmax,
            cfg.ring_rmax_h,
            cfg.ring_max_scale_h,
            cfg.ring_bridge,
        ),
    )
    t = SEED_CACHE.get(key)
    if t is not None:
        return t, False
    t = SeedTable(lm, field_, cfg)
    t._tracer_ref = lm.raw_tracer  # keep the tracer alive so id() stays unique
    SEED_CACHE[key] = t
    return t, True


def clear_cache():
    SEED_CACHE.clear()


# ----------------------------------------------------------------------------- selection
def select(table, lm, beta_s, cfg):
    """Candidates: positions, spacing, score, and (beta, A) when the seed is a table point."""
    bl, Al, be, Ae = table.at(lm)
    ny, nx = len(table.ys), len(table.xs)
    h = cfg.h
    out = []  # (pos, spacing, score, beta or nan, A or nan, kind)
    r = bl - beta_s
    if cfg.rule == "ii":
        d, _ = _solve2(Al, -r)
        L = np.hypot(d[:, 0], d[:, 1])
        k = np.nonzero(np.isfinite(L) & (L <= cfg.c * h))[0]
        out.append(
            (table.lat[k], np.full(len(k), h), L[k] / h, bl[k], Al[k], np.zeros(len(k), int))
        )
    elif cfg.rule == "i":
        P = table.lat.reshape(ny, nx, 2)
        B = bl.reshape(ny, nx, 2)
        tris = [((0, 0), (1, 0), (1, 1)), ((0, 0), (1, 1), (0, 1))]
        for tri in tris:
            idx = [(slice(a, ny - 1 + a), slice(b, nx - 1 + b)) for a, b in tri]
            p0, p1, p2 = (P[i].reshape(-1, 2) for i in idx)
            b0, b1, b2 = (B[i].reshape(-1, 2) for i in idx)
            M = np.stack([b1 - b0, b2 - b0], axis=-1)
            w, _ = _solve2(M, beta_s - b0)
            ok = np.isfinite(w).all(1) & (w[:, 0] >= 0) & (w[:, 1] >= 0) & (w.sum(1) <= 1)
            pos = p0[ok] + w[ok, :1] * (p1[ok] - p0[ok]) + w[ok, 1:] * (p2[ok] - p0[ok])
            n = len(pos)
            out.append(
                (
                    pos,
                    np.full(n, h),
                    np.zeros(n),
                    np.full((n, 2), np.nan),
                    np.full((n, 2, 2), np.nan),
                    np.zeros(n, int),
                )
            )
    elif cfg.rule == "iii":
        R = r.reshape(ny, nx, 2)
        m = np.hypot(R[..., 0], R[..., 1])
        mp = np.pad(m, 1, constant_values=np.inf)
        ismin = np.ones_like(m, bool)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy or dx:
                    ismin &= m <= mp[1 + dy : ny + 1 + dy, 1 + dx : nx + 1 + dx]
        k = np.nonzero(ismin.ravel())[0]
        has_A = Al is not None
        out.append(
            (
                table.lat[k],
                np.full(len(k), h),
                m.ravel()[k] / h,
                bl[k],
                Al[k] if has_A else np.full((len(k), 2, 2), np.nan),
                np.zeros(len(k), int),
            )
        )
        cor = np.stack([R[:-1, :-1], R[1:, :-1], R[:-1, 1:], R[1:, 1:]])
        cell = np.all((cor.min(0) <= 0) & (cor.max(0) >= 0), -1)
        cy, cx = np.nonzero(cell)
        pos = np.stack([table.ys[cy] + h / 2, table.xs[cx] + h / 2], 1)
        n = len(pos)
        out.append(
            (
                pos,
                np.full(n, h),
                np.zeros(n),
                np.full((n, 2), np.nan),
                np.full((n, 2, 2), np.nan),
                np.zeros(n, int),
            )
        )
    else:
        raise ValueError(cfg.rule)
    if len(table.extra):
        re = be - beta_s
        d, _ = _solve2(Ae, -re)
        L = np.hypot(d[:, 0], d[:, 1])
        k = np.nonzero(np.isfinite(L) & (L <= cfg.c * table.extra_sp))[0]
        out.append(
            (
                table.extra[k],
                table.extra_sp[k],
                L[k] / table.extra_sp[k],
                be[k],
                Ae[k],
                table.extra_kind[k],
            )
        )
    pos, sp, score, b, A, kind = (np.concatenate([o[i] for o in out]) for i in range(6))
    order = np.argsort(score, kind="stable")
    n_all = len(order)
    keep = order[: cfg.K]
    return (
        pos[keep],
        sp[keep],
        b[keep],
        A[keep],
        kind[keep],
        n_all,
        {k: int(np.sum(kind == v)) for k, v in (("lattice", 0), ("ring", 1), ("crit", 2))},
    )


# ----------------------------------------------------------------------------- polish
def newton(lm, x, sp, b, A, beta_s, cfg, field_):
    """Fixed-iteration damped Newton. Returns x, residual vector r, A at x, and eval counts."""
    x = x.copy()
    n = len(x)
    pt_iters = 0
    if n == 0:
        return (
            x,
            np.zeros((0, 2)),
            np.zeros(0),
            np.zeros((0, 2, 2)),
            {"newton_pt_iters": 0, "init_evals_pts": 0},
        )
    unknown = ~np.isfinite(b).all(1) | ~np.isfinite(A).reshape(n, -1).all(1)
    if unknown.any():
        bb, AA = eval_beta_jac(lm, x[unknown])
        b, A = b.copy(), A.copy()
        b[unknown], A[unknown] = bb, AA
    n_init = int(unknown.sum())
    r = b - beta_s
    rn = np.hypot(r[:, 0], r[:, 1])
    cap0 = cfg.cap_factor * sp
    cap = cap0.copy()
    lim = 2.0 * field_["size"]
    alive = np.isfinite(rn)
    for _ in range(cfg.n_iter):
        d, det = _solve2(A, -r)
        L = np.hypot(d[:, 0], d[:, 1])
        alive &= np.isfinite(L) & (np.abs(x - np.asarray(field_["origin"])).max(1) < lim)
        # frozen = converged to round-off: further iterations would not move it
        act = np.nonzero(alive & ~((rn < 1e-13) | (L < 1e-13)))[0]
        pt_iters += 0  # fixed-iteration accounting is done below (all n points, every iteration)
        if not len(act):
            continue
        s = np.minimum(1.0, cap[act] / np.maximum(L[act], 1e-300))
        trial = x[act] + s[:, None] * d[act]
        bt, At = eval_beta_jac(lm, trial)
        rt = bt - beta_s
        rtn = np.hypot(rt[:, 0], rt[:, 1])
        good = np.isfinite(rtn) & (rtn < rn[act])
        g = act[good]
        x[g], r[g], rn[g], A[g] = trial[good], rt[good], rtn[good], At[good]
        cap[g] = np.minimum(2 * cap[g], cap0[g])
        cap[act[~good]] *= 0.5
    pt_iters = n * cfg.n_iter  # the static-shape cost: every slot, every iteration
    return x, r, rn, A, {"newton_pt_iters": pt_iters, "init_evals_pts": n_init}


def finalize(x, r, rn, A, cfg):
    d, det = _solve2(A, -r)
    L = np.hypot(d[:, 0], d[:, 1])
    ok = np.isfinite(rn) & (rn < ACC_RES) & np.isfinite(L) & (L < ACC_STEP) & np.isfinite(det)
    idx = np.nonzero(ok)[0]
    idx = idx[np.argsort(rn[idx], kind="stable")]
    keep = []
    for i in idx:
        if not keep or np.hypot(*(x[keep] - x[i]).T).min() > DEDUP:
            keep.append(i)
    keep = np.asarray(keep, int)
    det_k = det[keep]
    mu = 1.0 / det_k
    parity = np.sign(det_k).astype(int)
    psum = int(parity.sum())
    cut = np.abs(mu) > cfg.mu_thr
    return x[keep][cut], mu[cut], parity[cut], psum, int(ok.sum()), len(keep)


def solve(lm, beta_s, field_, cfg: SeedConfig) -> dict:
    beta_s = np.asarray(beta_s, float)
    t0 = time.perf_counter()
    table, built = get_table(lm, field_, cfg)
    x, sp, b, A, kind, n_all, by_kind = select(table, lm, beta_s, cfg)
    xs, r, rn, Af, nst = newton(lm, x, sp, b, A, beta_s, cfg, field_)
    imgs, mu, parity, psum, n_conv, n_dedup = finalize(xs, r, rn, Af, cfg)
    n_cand = len(x)
    newton_jaxeq = 3 * (nst["newton_pt_iters"] + nst["init_evals_pts"])
    seed_pts = table.n_lat + table.n_ring + table.n_crit
    stats = {
        "seed_points": seed_pts,
        "seed_lattice": table.n_lat,
        "seed_ring": table.n_ring,
        "seed_crit": table.n_crit,
        "seed_jaxeq": table.jaxeq,
        "built_table": int(built),
        "seed_jaxeq_charged": table.jaxeq if built else 0,
        "cand_total": n_all,
        "cand": n_cand,
        "overflow": max(0, n_all - cfg.K),
        "cand_lattice": by_kind["lattice"],
        "cand_ring": by_kind["ring"],
        "cand_crit": by_kind["crit"],
        "newton_pt_iters": nst["newton_pt_iters"],
        "newton_init_pts": nst["init_evals_pts"],
        "newton_jaxeq": newton_jaxeq,
        "converged": n_conv,
        "distinct": n_dedup,
        "returned": len(imgs),
        "parity_sum": psum,
        # compile-time proxy: seed table (1, +1 with crit seeds), initial eval of non-table seeds (0/1),
        # Newton body (1 under lax.fori_loop; n_iter if unrolled)
        "call_sites_fori": table.calls + int(nst["init_evals_pts"] > 0) + 1,
        "call_sites_unrolled": table.calls + int(nst["init_evals_pts"] > 0) + cfg.n_iter,
        "wall_s": time.perf_counter() - t0,
    }
    return {
        "images": imgs,
        "mu": mu,
        "parity": parity,
        "parity_sum": psum,
        "stats": stats,
        "flags": {"overflow": n_all > cfg.K},
    }


def solve_fn(cfg):
    def fn(problem):
        return solve(problem.lensmap, problem.beta, problem.field, cfg)

    return fn
