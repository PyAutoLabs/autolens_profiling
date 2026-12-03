"""
Adversarial checks of option A5 (analytic curvature tolerance) for the plan
wiki/project/plan.md. Pure NumPy, no PyAutoLens. Runs in well under a minute.

Lens: SIS(b=1, centre 0) + external shear (gamma along x) [+ optional SIS member].
  beta(theta) = theta - b*theta/|theta| - Gamma theta - b_m*(theta-c_m)/|theta-c_m|
D^2 alpha_SIS = b * D^2(x/|x|); sup_{|u|=1} |D^2(x/|x|)[u,u]|_2 = (2/sqrt3)/r^2 (derived in
the review; checked numerically in check_constant()).

Parts:
 1. check_constant: the SIS second-derivative constant (2/sqrt3, not 1) and the
    vector-valued interpolation bound |f - L f| <= M R^2 / 2 on random triangles.
 2. cored_profile_trap: for a cored isothermal, |D^2 alpha| at the triangle's nearest
    point underestimates sup over the triangle (|D^2 alpha|(0) = 0).
 3. kept_set: hierarchical equilateral-triangle refinement with the A5 rule
    (no padding), counting kept triangles per level for: generic quad, near-ring
    (gamma -> 0, beta ~ 0), fold, cusp, and an SIS member beside an image; checks
    that every true root is inside a kept triangle at every level.
"""
import numpy as np

C_SIS = 2.0 / np.sqrt(3.0)
rng = np.random.default_rng(1)


# ----------------------------------------------------------------------------- lens
class Lens:
    def __init__(self, b=1.0, gamma=0.1, members=(), core=0.0):
        self.b, self.g, self.core = b, gamma, core
        self.members = [(np.asarray(c, float), bm) for c, bm in members]

    def alpha(self, x):
        x = np.asarray(x, float)
        r = np.hypot(x[..., 0], x[..., 1])
        if self.core > 0:
            s = self.core
            with np.errstate(all="ignore"):
                fac = np.where(r > 0, self.b * (np.sqrt(r**2 + s**2) - s) / r**2, 0.0)
            a = fac[..., None] * x
        else:
            with np.errstate(all="ignore"):
                a = self.b * x / r[..., None]
        a = a + np.stack([self.g * x[..., 0], -self.g * x[..., 1]], -1)
        for c, bm in self.members:
            d = x - c
            rr = np.hypot(d[..., 0], d[..., 1])
            with np.errstate(all="ignore"):
                a = a + bm * d / rr[..., None]
        return a

    def f(self, x):
        return np.asarray(x, float) - self.alpha(x)

    def jac(self, x, h=1e-7):
        x = np.asarray(x, float)
        J = np.empty(x.shape[:-1] + (2, 2))
        for j in range(2):
            e = np.zeros(2)
            e[j] = h
            J[..., :, j] = (self.f(x + e) - self.f(x - e)) / (2 * h)
        return J

    def centres(self):
        return [(np.zeros(2), self.b)] + self.members


def d2_norm(fun, x, h=1e-4, n_dir=721):
    """sup_{|u|=1} |D^2 fun(x)[u,u]|_2 by central second differences."""
    best = 0.0
    for psi in np.linspace(0, np.pi, n_dir):
        u = np.array([np.cos(psi), np.sin(psi)])
        v = (fun(x + h * u) - 2 * fun(x) + fun(x - h * u)) / h**2
        best = max(best, float(np.hypot(*v)))
    return best


# ------------------------------------------------------------------ 1. the constant
def check_constant():
    sis = lambda x: x / np.hypot(*x)
    vals = [d2_norm(sis, np.array([r, 0.0]), h=1e-4 * r) * r**2 for r in (0.3, 1.0, 3.0)]
    print(f"[1] sup_u |D^2(x/|x|)[u,u]| * r^2 = {vals}  (2/sqrt3 = {C_SIS:.5f})")
    # tangential-only curvature b/r^2 underestimates by 2/sqrt3:
    # find a triangle where the tangential-curvature tolerance fails but 2/sqrt3 holds.
    worst_ratio_true, worst_ratio_tang = 0.0, 0.0
    lens = Lens(b=1.0, gamma=0.0)
    for _ in range(20000):
        cen = rng.uniform(-3, 3, 2)
        if np.hypot(*cen) < 0.5:
            continue
        side = rng.uniform(0.01, 0.4)
        ang = rng.uniform(0, 2 * np.pi)
        V = cen + side * np.array(
            [[np.cos(ang + k * 2 * np.pi / 3), np.sin(ang + k * 2 * np.pi / 3)] for k in range(3)]
        ) * rng.uniform(0.5, 1.5, (3, 1))
        R = circumradius(V)
        dmin = tri_dist_to_point(V[None], np.zeros(2))[0]
        if dmin <= 0:
            continue
        lam = rng.dirichlet(np.ones(3), 400)
        X = lam @ V
        err = np.hypot(*(lens.f(X) - lam @ lens.f(V)).T).max()
        worst_ratio_true = max(worst_ratio_true, err / (C_SIS / dmin**2 * R**2 / 2))
        worst_ratio_tang = max(worst_ratio_tang, err / (1.0 / dmin**2 * R**2 / 2))
    print(
        f"[1] random triangles: max err/bound with M=(2/sqrt3)b/d^2: {worst_ratio_true:.3f}; "
        f"with M=b/d^2 (tangential only): {worst_ratio_tang:.3f}"
    )
    # A targeted triangle: elongated along the direction psi* where |D^2[u,u]| peaks.
    # sin^2 psi = 2/3 relative to the radial direction.
    r0 = 1.0
    psi = np.arcsin(np.sqrt(2 / 3))
    u = np.array([np.cos(psi), np.sin(psi)])
    best = (0, None)
    for L in (0.02, 0.05, 0.1):
        for w in (1e-4, 1e-3):
            nrm = np.array([-u[1], u[0]])
            p0 = np.array([r0, 0.0])
            V = np.array([p0 - L * u, p0 + L * u, p0 + w * nrm])
            R = circumradius(V)
            dmin = tri_dist_to_point(V[None], np.zeros(2))[0]
            X = np.array([p0])
            lam = barycentric(V, p0)
            err = np.hypot(*(lens.f(X)[0] - lam @ lens.f(V)))
            ratio_t = err / (1.0 / dmin**2 * R**2 / 2)
            ratio_c = err / (C_SIS / dmin**2 * R**2 / 2)
            if ratio_t > best[0]:
                best = (ratio_t, (L, w, ratio_c))
    print(
        f"[1] needle triangle along the worst direction: err / (tangential bound) = {best[0]:.3f}, "
        f"err / (2/sqrt3 bound) = {best[1][2]:.3f}  (L, w = {best[1][:2]})"
    )


def barycentric(V, p):
    T = np.array([V[0] - V[2], V[1] - V[2]]).T
    l12 = np.linalg.solve(T, p - V[2])
    return np.array([l12[0], l12[1], 1 - l12.sum()])


def circumradius(V):
    a = np.linalg.norm(V[1] - V[2])
    b = np.linalg.norm(V[0] - V[2])
    c = np.linalg.norm(V[0] - V[1])
    e1, e2 = V[1] - V[0], V[2] - V[0]
    area = 0.5 * abs(e1[0] * e2[1] - e1[1] * e2[0])
    return a * b * c / (4 * area) if area > 0 else np.inf


# ------------------------------------------------------------ geometry (vectorised)
def seg_dist(p, a, b):
    ab = b - a
    t = np.clip(np.einsum("ni,ni->n", p - a, ab) / np.maximum(np.einsum("ni,ni->n", ab, ab), 1e-300), 0, 1)
    q = a + t[:, None] * ab
    return np.hypot(*(p - q).T)


def tri_dist_to_point(T, p):
    """Distance from point p to each (filled) triangle T (n, 3, 2); 0 if inside."""
    p = np.broadcast_to(p, (T.shape[0], 2))
    a, b, c = T[:, 0], T[:, 1], T[:, 2]
    cr = lambda u, v: u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    s1, s2, s3 = cr(b - a, p - a), cr(c - b, p - b), cr(a - c, p - c)
    inside = ((s1 >= 0) & (s2 >= 0) & (s3 >= 0)) | ((s1 <= 0) & (s2 <= 0) & (s3 <= 0))
    d = np.minimum(np.minimum(seg_dist(p, a, b), seg_dist(p, b, c)), seg_dist(p, c, a))
    return np.where(inside, 0.0, d)


# -------------------------------------------------------- 2. cored profile pitfall
def cored_profile_trap():
    s = 0.05
    lens = Lens(b=1.0, gamma=0.0, core=s)
    alpha = lambda x: lens.alpha(x[None])[0]
    rs = np.array([1e-3, 0.25 * s, 0.5 * s, s, 2 * s, 4 * s])
    vals = [d2_norm(alpha, np.array([r, 0.0]), h=min(1e-4, r / 10)) for r in rs]
    print("[2] cored isothermal (s = 0.05): sup_u|D^2 alpha| at r =", dict(zip(rs.round(4), np.round(vals, 2))))
    # Triangle whose nearest point to the core centre is 0.001 away (centre just outside an edge):
    # naive M = |D^2 alpha| evaluated at that nearest distance, versus the true sup over the triangle.
    side = 4 * s
    V = side / np.sqrt(3) * np.array([[np.cos(a), np.sin(a)] for a in np.pi / 2 + np.arange(3) * 2 * np.pi / 3])
    V = V - np.array([0.0, V[:, 1].min()]) + np.array([0.0, 1e-3])  # bottom edge at y = +0.001
    lam = rng.dirichlet(np.ones(3), 40000)
    X = lam @ V
    err = np.hypot(*(lens.f(X) - lam @ lens.f(V)).T).max()
    R = circumradius(V)
    M_naive = d2_norm(alpha, np.array([1e-3, 0.0]), h=1e-4)
    M_true = max(d2_norm(alpha, x, h=1e-4) for x in X[:300])
    print(
        f"[2] triangle side {side}, nearest point 0.001 from the core: max |f - Lf| = {err:.4f}; "
        f"tolerance with M = |D^2 alpha|(0.001) = {M_naive:.1f}: {M_naive * R**2 / 2:.4f} (FAILS if < err); "
        f"with M = sup over triangle ~ {M_true:.1f}: {M_true * R**2 / 2:.4f}"
    )


# ----------------------------------------------------------- 3. A5 kept-set sizes
H = np.sqrt(3) / 2


def initial_lattice(half, side):
    tris = []
    ny = int(np.ceil(2 * half / (H * side))) + 1
    nx = int(np.ceil(2 * half / side)) + 2
    for j in range(ny):
        y0 = -half + j * H * side
        for i in range(nx):
            x0 = -half - side + i * side + (0.5 * side if j % 2 else 0.0)
            tris.append([[x0, y0], [x0 + side, y0], [x0 + 0.5 * side, y0 + H * side]])
            tris.append([[x0 + side, y0], [x0 + 1.5 * side, y0 + H * side], [x0 + 0.5 * side, y0 + H * side]])
    return np.array(tris)


def children(T):
    a, b, c = T[:, 0], T[:, 1], T[:, 2]
    ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
    return np.concatenate(
        [np.stack(s, 1) for s in ([a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca])]
    )


def a5_tolerance(T, lens, rule):
    """Per-triangle tolerance. rule: 'c2' = sum_p M_p R^2/2 (inf if centre inside);
    'c2c0' = sum_p min(M_p R^2/2, osc_p) with osc_p = 2 b_p (bounded-deflection profiles)."""
    side = np.hypot(*(T[:, 0] - T[:, 1]).T)
    R = side / np.sqrt(3)
    tol = np.zeros(T.shape[0])
    for c, b in lens.centres():
        d = tri_dist_to_point(T, c)
        with np.errstate(divide="ignore"):
            c2 = np.where(d > 0, C_SIS * b / d**2 * R**2 / 2, np.inf)
        tol += np.minimum(c2, 2 * b) if rule == "c2c0" else c2
    return tol * (1 + 1e-9) + 1e-13


def true_roots(lens, beta, half=3.0, h=0.01):
    """All roots in the box: batched damped Newton from every lattice point with |r| < 3h."""
    ys = np.arange(-half, half + h, h)
    X = np.stack(np.meshgrid(ys, ys, indexing="ij"), -1).reshape(-1, 2)
    r = np.hypot(*(lens.f(X) - beta).T)
    x = X[r < 3 * h].copy()
    for _ in range(80):
        res = lens.f(x) - beta
        J = lens.jac(x)
        det = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
        det = np.where(np.abs(det) > 1e-300, det, 1e-300)
        dx = np.stack([J[:, 1, 1] * res[:, 0] - J[:, 0, 1] * res[:, 1],
                       -J[:, 1, 0] * res[:, 0] + J[:, 0, 0] * res[:, 1]], -1) / det[:, None]
        n = np.hypot(*dx.T)
        dx *= np.minimum(1.0, 4 * h / np.maximum(n, 1e-300))[:, None]
        x = x - dx
    ok = np.hypot(*(lens.f(x) - beta).T) < 1e-11
    roots = []
    for p in x[ok]:
        if all(np.hypot(*(p - q)) > 1e-7 for q in roots):
            roots.append(p)
    roots = np.array(roots).reshape(-1, 2)
    mu = 1 / np.linalg.det(lens.jac(roots)) if len(roots) else np.zeros(0)
    return roots, mu


def run_a5(lens, beta, half=3.0, side0=0.5, levels=12, rule="c2", strict=False):
    T = initial_lattice(half, side0)
    roots, mu = true_roots(lens, beta, half)
    counts, lost = [], []
    for lev in range(levels):
        F = lens.f(T.reshape(-1, 2)).reshape(-1, 3, 2)
        dist = tri_dist_to_point(F, beta)
        dist = np.where(np.isfinite(dist), dist, 0.0)  # vertex on a singular centre: keep
        tol = np.zeros_like(dist) if strict else a5_tolerance(T, lens, rule)
        keep = dist <= tol
        K = T[keep]
        counts.append(int(keep.sum()))
        # is every true root inside some kept triangle?
        miss = [i for i, x in enumerate(roots) if not (tri_dist_to_point(K, x) == 0).any()] if len(K) else list(range(len(roots)))
        lost.append(miss)
        T = children(K)
    return roots, mu, counts, lost


def kept_set():
    cases = [
        ("quad generic   g=0.1  beta=(0.03,0.02)", Lens(1, 0.1), [0.03, 0.02]),
        ("cusp", Lens(1, 0.1), 0.0),
        ("fold", Lens(1, 0.1), np.pi / 4),
        ("near-ring g=0.01 beta=(1e-3,5e-4)", Lens(1, 0.01), [1e-3, 5e-4]),
        ("near-ring g=0.001 beta=(1e-4,5e-5)", Lens(1, 0.001), [1e-4, 5e-5]),
    ]
    # fold: caustic of SIS+shear along x-axis: tangential caustic tip at beta_x = 2g b/(1-g)?? find numerically
    out = []
    for name, lens, beta in cases:
        if np.ndim(beta) == 0:
            # bisect outward along direction `beta` for the 4 -> 2 image transition
            ang = float(beta)
            u = np.array([np.cos(ang), np.sin(ang)])
            lo, hi = 0.0, 0.4
            for _ in range(22):
                mid = 0.5 * (lo + hi)
                n = len(true_roots(lens, mid * u, h=0.02)[0])
                lo, hi = (mid, hi) if n >= 4 else (lo, mid)
            beta = (lo - 1e-4) * u
            name = f"{name} g=0.1, 1e-4 inside caustic"
        beta = np.asarray(beta, float)
        for rule in ("strict", "c2", "c2c0"):
            roots, mu, counts, lost = run_a5(lens, beta, rule=rule, strict=(rule == "strict"))
            nlost = sorted({i for l in lost for i in l})
            first = [next((k for k, l in enumerate(lost) if i in l), None) for i in nlost]
            print(
                f"[3] {name:42s} {rule:6s} roots={len(roots)} |mu|min={np.abs(mu).min() if len(mu) else 0:.2f} "
                f"kept/level={counts}  lost(root:level)={dict(zip(nlost, first))}"
            )
            out.append((name, rule, counts))

def member_case():
    host = Lens(1, 0.1)
    beta = np.array([0.03, 0.02])
    roots, mu = true_roots(host, beta)
    c_m = roots[0] + np.array([0.02, 0.01])
    lens = Lens(1, 0.1, members=[(c_m, 0.03)])
    for rule in ("strict", "c2", "c2c0"):
        roots, mu, counts, lost = run_a5(lens, beta, rule=rule, strict=(rule == "strict"), levels=12)
        nlost = sorted({i for l in lost for i in l})
        first = [next((k for k, l in enumerate(lost) if i in l), None) for i in nlost]
        print(
            f"[3] SIS member b=0.03 beside an image       {rule:6s} roots={len(roots)} "
            f"|mu|={np.round(np.abs(mu), 2).tolist()} kept/level={counts} lost(root:level)={dict(zip(nlost, first))}"
        )


if __name__ == "__main__":
    import sys
    parts = sys.argv[1:] or ["1", "2", "3"]
    if "1" in parts:
        check_constant()
    if "2" in parts:
        cored_profile_trap()
    if "3" in parts:
        kept_set()
    if "m" in parts:
        member_case()


def many_members():
    """30 SIS members (b=0.03) scattered away from the images: 'never discard a triangle
    holding a singular centre' (c2) versus the C0 oscillation bound min(., 2 b) (c2c0)."""
    r = np.random.default_rng(3)
    ang = r.uniform(0, 2 * np.pi, 30)
    rad = r.uniform(2.3, 2.9, 30)
    mem = [((rr * np.cos(a), rr * np.sin(a)), 0.03) for rr, a in zip(rad, ang)]
    lens = Lens(1, 0.1, members=mem)
    beta = np.array([0.03, 0.02])
    for rule in ("c2", "c2c0"):
        roots, mu, counts, lost = run_a5(lens, beta, rule=rule, levels=12)
        print(f"[4] 30 members b=0.03 away from images  {rule:5s} roots={len(roots)} kept/level={counts} lost={sorted({i for l in lost for i in l})}")


if __name__ == "__main__" and "4" in __import__("sys").argv[1:]:
    many_members()


def scaling():
    """Peak kept-set size under A5 (c2) vs proximity to a cusp and vs ring degeneracy."""
    lens = Lens(1, 0.1)
    u = np.array([1.0, 0.0])
    lo, hi = 0.0, 0.4
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        n = len(true_roots(lens, mid * u, h=0.02)[0])
        lo, hi = (mid, hi) if n >= 4 else (lo, mid)
    for delta in (1e-2, 1e-4, 1e-6):
        roots, mu, counts, lost = run_a5(lens, (lo - delta) * u, rule="c2", levels=15)
        print(f"[5] cusp, beta {delta:g} inside: roots={len(roots)} peak kept={max(counts)} at level {int(np.argmax(counts))} counts={counts} lost={sorted({i for l in lost for i in l})}")
    for g in (0.03, 0.01, 0.003, 0.001, 0.0003):
        lens = Lens(1, g)
        beta = np.array([0.1, 0.05]) * g
        roots, mu, counts, lost = run_a5(lens, beta, rule="c2", levels=13)
        print(f"[5] near-ring gamma={g:g}: roots={len(roots)} peak kept={max(counts)} at level {int(np.argmax(counts))} lost={sorted({i for l in lost for i in l})}")


if __name__ == "__main__" and "5" in __import__("sys").argv[1:]:
    scaling()
