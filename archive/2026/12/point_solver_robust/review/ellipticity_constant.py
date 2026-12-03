"""
How much does ellipticity raise the second-derivative bound M(r) = C * b / r^2 of an
isothermal profile above the spherical C = 2/sqrt(3)? Uses PyAutoLens Isothermal
deflections and finite differences: C(q) = max over position angle at r=1 of
sup_u |D^2 alpha[u,u]| * r^2 / b.
"""
import numpy as np
import autolens as al


def d2sup(defl, x, h=1e-4, n_dir=181):
    best = 0.0
    for psi in np.linspace(0, np.pi, n_dir):
        u = np.array([np.sin(psi), np.cos(psi)])  # (y, x)
        pts = np.array([x + h * u, x, x - h * u])
        a = np.asarray(defl(al.Grid2DIrregular(pts)))
        v = (a[0] - 2 * a[1] + a[2]) / h**2
        best = max(best, float(np.hypot(*v)))
    return best


for q in (1.0, 0.8, 0.6, 0.4, 0.2):
    e1 = (1 - q) / (1 + q)
    prof = al.mp.Isothermal(centre=(0.0, 0.0), einstein_radius=1.0, ell_comps=(0.0, e1))
    vals = []
    for phi in np.linspace(0, np.pi / 2, 19):
        x = np.array([np.sin(phi), np.cos(phi)])
        vals.append(d2sup(prof.deflections_yx_2d_from, x))
    print(f"q={q:.1f}: max_phi sup_u |D^2 alpha| r^2 / b = {max(vals):.3f}  (min over phi {min(vals):.3f}; sphere 1.155)")
