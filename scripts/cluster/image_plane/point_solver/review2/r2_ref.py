"""review2: my own references for the unit elliptical NFW (kappa_s = r_s = 1), written from the formulas, not from the
project's mpmath code.

keeton_alpha(x, y, q): Keeton (2001) eq. for homoeoidal kappa(xi), xi^2 = x^2 + y^2/q^2:
    alpha_x = q x int_0^1 kappa(xi(u)) / w^(1/2) du,  alpha_y = q y int_0^1 kappa(xi(u)) / w^(3/2) du,
    w = 1 - (1 - q^2) u, xi(u)^2 = u (x^2 + y^2 / w),  kappa = 2 g, g(a) = (1 - F(a)) / (a^2 - 1).
closed_alpha(x, y, q): HK24 closed form in complex arithmetic at high precision (for speed; checked against keeton).
jac_fd(f, x, y, q): D alpha by 6th-order central differences at high precision.
"""

import mpmath as mp


def g(a):
    a = mp.mpf(a)
    s = 1 - a * a
    if abs(s) < mp.mpf("1e-6"):
        return mp.fsum(s ** (k - 1) / (2 * k + 1) for k in range(1, 30))
    if a < 1:
        F = mp.log((1 + mp.sqrt(s)) / a) / mp.sqrt(s)
    else:
        F = mp.atan(mp.sqrt(-s)) / mp.sqrt(-s)
    return (1 - F) / (a * a - 1)


def keeton_alpha(x, y, q, dps=30):
    with mp.workdps(dps):
        x, y, q = mp.mpf(x), mp.mpf(y), mp.mpf(q)
        e2 = 1 - q * q
        xi = lambda u: mp.sqrt(u * (x * x + y * y / (1 - e2 * u)))
        kap = lambda u: 2 * g(xi(u)) if u > 0 else mp.mpf(0)
        # split where xi(u) = 1 (if inside) plus geometric points near 0 (log singularity)
        pts = [mp.mpf(0)] + [mp.mpf(10) ** (-k) for k in range(12, 0, -2)] + [mp.mpf(1)]
        if xi(mp.mpf(1)) > 1:
            u1 = mp.findroot(
                lambda u: xi(u) - 1,
                (mp.mpf(0), mp.mpf(1)),
                solver="bisect" if False else "anderson",
            )
            if 0 < u1 < 1:
                pts.append(u1)
        pts = sorted(set(pts))
        J0 = mp.quad(lambda u: kap(u) / mp.sqrt(1 - e2 * u), pts)
        J1 = mp.quad(lambda u: kap(u) / (1 - e2 * u) ** 1.5, pts)
        return q * x * J0, q * y * J1


def closed_alpha(x, y, q, dps=60):
    with mp.workdps(dps):
        x, y, q = mp.mpf(x), mp.mpf(y), mp.mpf(q)
        e2 = 1 - q * q
        z = mp.mpc(x, y)
        if x == 0 and y == 0:
            return mp.mpf(0), mp.mpf(0)
        xi = mp.sqrt(x * x + y * y / (q * q))
        s = 1 - xi * xi
        if abs(s) < mp.mpf("1e-20"):
            F = mp.fsum(s**k / (2 * k + 1) for k in range(0, 10))
        elif s > 0:
            F = mp.log((1 + mp.sqrt(s)) / xi) / mp.sqrt(s)
        else:
            F = mp.atan(mp.sqrt(-s)) / mp.sqrt(-s)
        den = q * x * x + y * y
        f3 = mp.atan(x * y * (1 - q) / den) if den != 0 else mp.mpf(0)
        N = F * mp.mpc(q * q * x, y) + q * z * (mp.log(abs(z)) - mp.log(1 + q) - 1j * f3)
        a = 4 * N / (z * z - e2)
        return a.real, -a.imag


def jac_fd(x, y, q, dps=60, h=None, f=closed_alpha):
    with mp.workdps(dps):
        x, y = mp.mpf(x), mp.mpf(y)
        r = mp.sqrt(x * x + y * y)
        h = mp.mpf(h) if h is not None else mp.mpf("1e-12") * min(r, 1)
        c = [(1, mp.mpf(45) / 60), (2, mp.mpf(-9) / 60), (3, mp.mpf(1) / 60)]
        J = [[0, 0], [0, 0]]
        for j, (dx, dy) in enumerate(((h, 0), (0, h))):
            acc = [mp.mpf(0), mp.mpf(0)]
            for k, w in c:
                fp = f(x + k * dx, y + k * dy, q, dps)
                fm = f(x - k * dx, y - k * dy, q, dps)
                for i in range(2):
                    acc[i] += w * (fp[i] - fm[i])
            for i in range(2):
                J[i][j] = acc[i] / h
        return J


def hess_fd(x, y, q, dps=80, h=None):
    """D^2 alpha[i, j, k] by central differences of jac_fd (dps high)."""
    with mp.workdps(dps):
        x, y = mp.mpf(x), mp.mpf(y)
        r = mp.sqrt(x * x + y * y)
        h = mp.mpf(h) if h is not None else mp.mpf("1e-10") * min(r, 1)
        H = [[[0, 0], [0, 0]], [[0, 0], [0, 0]]]
        for k, (dx, dy) in enumerate(((h, 0), (0, h))):
            Jp = jac_fd(x + dx, y + dy, q, dps, h=h * mp.mpf("1e-8"))
            Jm = jac_fd(x - dx, y - dy, q, dps, h=h * mp.mpf("1e-8"))
            for i in range(2):
                for j in range(2):
                    H[i][j][k] = (Jp[i][j] - Jm[i][j]) / (2 * h)
        return H
